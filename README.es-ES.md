# peek-dspy

Una implementación en DSPy de [PEEK](https://arxiv.org/abs/2605.19932): un mapa de contexto auto-actualizable que reside en el prompt de tu agente y acumula conocimiento estructural sobre un contexto externo recurrente (un repositorio, un corpus, un conjunto de documentos) a través de múltiples llamadas.

Envuelve cualquier `dspy.Module`. El mapa crece automáticamente; un presupuesto de tokens lo mantiene acotado.

```python
import dspy
from peek_dspy import PEEK

class QA(dspy.Signature):
    """Answer a question about the codebase."""
    question: str = dspy.InputField()
    answer:   str = dspy.OutputField()

dspy.configure(lm=dspy.LM("anthropic/claude-sonnet-4-6"))

agent  = dspy.ReAct(QA, tools=[read_file, grep, list_files])
policy = PEEK(
    agent,
    token_budget=10_000,       # max tokens kept in the context map
    freeze_after=3,            # stop updating after N calls (None = always update)
    question_field="question", # field forwarded to the distiller as the task description
)

for q in questions:
    pred = policy(question=q)  # map accumulates here
    print(pred.answer)

print(policy.current_map_text)
```

Después de cada llamada, un Distiller separa el trabajo de orientación del trabajo específico de la pregunta, un Cartographer emite ediciones de `ADD` / `DELETE` / `REPLACE`, y un Evictor recorta el mapa al `token_budget` eliminando primero las secciones de bajo valor.

## Install

```bash
poetry install
export ANTHROPIC_API_KEY=sk-...
poetry run python examples/codebase_qa.py
```


## References

Paper: [arxiv.org/abs/2605.19932](https://arxiv.org/abs/2605.19932) 

Upstream: [github.com/zhuohangu/peek](https://github.com/zhuohangu/peek)
