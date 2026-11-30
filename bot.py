
import os
import discord
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

TOKEN = os.environ["DISCORD_TOKEN"]

MODEL_REPO = "tensorblock/Qwen_Qwen3-0.6B-GGUF"
MODEL_FILE = "Qwen3-0.6B-Q4_K_M.gguf"

print("Downloading model...")

model_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename=MODEL_FILE
)

print("Loading Qwen3...")

llm = Llama(
    model_path=model_path,
    n_ctx=2048,
    n_threads=1,
    verbose=False
)

print("Qwen3 loaded!")

intents = discord.Intents.default()
intents.message_content = True
intents.messages = True

client = discord.Client(intents=intents)

# Conversation history, separated by channel
histories = {}

SYSTEM_PROMPT = (
    "You are a helpful and conversational AI assistant. "
    "Answer naturally and avoid unnecessarily long responses."
)

@client.event
async def on_ready():
    print(f"Logged in as {client.user}")

@client.event
async def on_message(message):

    if message.author.bot:
        return

    if client.user not in message.mentions:
        return

    prompt = message.content.replace(
        f"<@{client.user.id}>", ""
    ).replace(
        f"<@!{client.user.id}>", ""
    ).strip()

    channel_id = message.channel.id

    history = histories.get(channel_id, [])

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    messages.extend(history)
    messages.append({
        "role": "user",
        "content": prompt
    })

    async with message.channel.typing():

        result = llm.create_chat_completion(
            messages=messages,
            max_tokens=150,
            temperature=0.7
        )

        answer = result["choices"][0]["message"]["content"]

    history.append({
        "role": "user",
        "content": prompt
    })

    history.append({
        "role": "assistant",
        "content": answer
    })

    # Keep the latest 10 messages
    histories[channel_id] = history[-10:]

    # Discord message limit
    for i in range(0, len(answer), 1900):
        await message.reply(
            answer[i:i+1900] if i == 0 else answer[i:i+1900],
            mention_author=False
        )

client.run(TOKEN)
