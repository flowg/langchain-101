/**
 * Langchain imports
 */
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { ChatMistralAI } from "@langchain/mistralai";

const model = new ChatMistralAI({
    model: "mistral-large-latest",
    temperature: 0
});

const systemTemplate = "Translate the following from English into {language}";
const promptTemplate = ChatPromptTemplate.fromMessages([
    ["system", systemTemplate],
    ["user", "{text}"],
]);
const promptValue = await promptTemplate.invoke({
    language: "italian",
    text: "hi!",
});

const response = await model.invoke(promptValue);
console.log(`${response.content}`);
