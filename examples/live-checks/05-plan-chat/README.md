# The console's plan chat (S19 stage 8, D204): the pool's own model writes a plan from words

Checks the chat works, not how good its model is: every description comes back, within the
chat's timeout, as either a plan the pool accepts (with its readback) or the model's words with
the pool's refusals — never anything else; one request at a time (`409`, naming the one in
flight); an answer is read once; a cancelled request gives its worker back; in the console, the
proposal is put in the builder with Undo. The proposals are printed for a person to judge.

Needs `console.plan_assistant.model` set to a chat model on the operator's own machines. The
console steps need Chrome or Chromium and a checkout of the repository, and a temporary admin key
(it is typed into the sign-in form). Spends nothing.

| | |
|---|---|
| Spends | Nothing |
| Needs | `console.plan_assistant.model` set; for the console steps, Chrome or Chromium and a temporary admin key |

```sh
python check.py --host mac-gemma
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207), the chat on gemma-4-e4b (Ollama, Apple silicon): 24 passed; answers in 8-64 s; a cancelled request gave its worker back in 0.4 s. Of six descriptions, the model wrote three plans the pool accepted — one of them what was asked — and three it refused with reasons: a small model's answers, held to the plan's schema.
