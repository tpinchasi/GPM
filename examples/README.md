# Examples

Small, complete programs against a GPM pool. Each reads the pool's address and your app key from
the environment and waits for capacity like every `gpm-client` call. The ones built on
`PoolClient` also print which build and host answered; through the OpenAI client those facts are
in each response's `X-GPM-*` headers.

```sh
pip install "gpm-client @ https://github.com/tpinchasi/GPM/releases/download/v0.45.0/gpm_client-0.9.0-py3-none-any.whl"
export GPM_URL=http://127.0.0.1:8080  # the pool's root
export GPM_API_KEY=gpma_your_app_key  # an app key from the pool's operator — never an admin key
```

| File | What it shows |
|---|---|
| [`ask_about_a_picture.py`](ask_about_a_picture.py) | A question about a picture, sent inline in a chat message |
| [`transcribe.py`](transcribe.py) | A recording turned into text — with timestamps if the build gives them |
| [`rerank.py`](rerank.py) | Documents ranked against a query, best first |
| [`chat_and_picture.py`](chat_and_picture.py) | A chat answer and a generated picture from two models on two engines, with one key — waiting visibly while the pool rents |
| [`same_answer_again.py`](same_answer_again.py) | The same request answered once and then given again from what the pool kept; a picture that is the same each time it is asked for, and another on request |
| [`openai_client.py`](openai_client.py) | The same through the official OpenAI client, with the pool's waiting underneath and the client's own retries off |
| [`pool-beyond-chat.yaml`](pool-beyond-chat.yaml) | For operators: the catalog and hosts these examples assume |
| [`pool-two-engines.yaml`](pool-two-engines.yaml) | For operators: a pool that rents Ollama and container machines side by side ([docs/several-engines.md](../docs/several-engines.md)) |
| [`hosts-from-inventory.py`](hosts-from-inventory.py) | For operators: the `hosts:` section of a pool's file written from a data center's inventory ([docs/on-prem.md](../docs/on-prem.md)) |

```sh
python ask_about_a_picture.py receipt.jpg "What is the total?"
python transcribe.py voice-note.m4a --language he
python transcribe.py meeting.mp3 --timestamps
python rerank.py "How do I reset my password?" faq/*.txt
python chat_and_picture.py "a lighthouse on a cliff at dusk, oil painting"
python same_answer_again.py voice-note.m4a
python same_answer_again.py --picture "the same two children, on a horse" --from photo.jpg
```

The model names are the ones in `pool-beyond-chat.yaml` (and, for `chat_and_picture.py`,
`pool-two-engines.yaml`); ask your operator for your pool's, or pass `--model`. What each model can do, and what happens when it cannot, is in
[docs/models-beyond-chat.md](../docs/models-beyond-chat.md).
