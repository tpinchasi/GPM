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

_Filled in from the live check before the release._
