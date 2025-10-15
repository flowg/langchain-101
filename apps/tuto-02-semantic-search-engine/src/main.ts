/**
 * Langchain imports
 */
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MistralAIEmbeddings } from "@langchain/mistralai";
import { MemoryVectorStore } from "langchain/vectorstores/memory";

/**
 * 3rd-party imports
 */
import { Bar } from "cli-progress";
import colors from "ansi-colors";

// Loading document to run the search into
const loader = new PDFLoader( "./assets/nke-10k-2023.pdf" );

const docs = await loader.load();
console.log( docs.length );

const textSplitter = new RecursiveCharacterTextSplitter( {
    chunkSize: 1000,
    chunkOverlap: 200,
} );

const allSplits = await textSplitter.splitDocuments( docs );
console.log( allSplits.length );

// Loading embeddings model
const embeddings = new MistralAIEmbeddings( {
    model: "mistral-embed"
} );
const vector1 = await embeddings.embedQuery( allSplits[ 0 ].pageContent );
const vector2 = await embeddings.embedQuery( allSplits[ 1 ].pageContent );

console.assert( vector1.length === vector2.length );
console.log( `Generated vectors of length ${vector1.length}\n` );

// Turning document content into embeddings in the vector store
const vectorStore = new MemoryVectorStore( embeddings );

console.log( "Adding documents" )
const progressBar = new Bar( {
    format: "Embedding documents 🦾 |" + colors.cyan( "{bar}" ) + "| {percentage}% || {value}/{total} Files 📑",
    barCompleteChar: "\u2588",
    barIncompleteChar: "\u2591",
    hideCursor: true
} );
progressBar.start( allSplits.length, 0 );
for ( const document of allSplits ) {
    await vectorStore.addDocuments( [document] );
    progressBar.increment();
}
progressBar.stop();

// Using a Retriever to ask questions about the document
const retriever = vectorStore.asRetriever({
    searchType: "mmr",
    searchKwargs: {
        fetchK: 1,
    },
});

const question1 = "When was Nike incorporated?";
const question2 = "What was Nike's revenue in 2023?";
const results = await retriever.batch([
    question1,
    question2,
]);

console.log( question1 );
console.log( results[ 0 ] );
console.log( question2 );
console.log( results[ 1 ] );
