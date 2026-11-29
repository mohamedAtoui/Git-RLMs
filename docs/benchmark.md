# Answer-key benchmark

`examples/benchmark_fixture.py` creates a deterministic, three-commit Git repository
with two authors. The answer key is written next to it. Fixtures are authored test
data, not empirical evidence about model quality.

```python
import json
from pathlib import Path
from git_rlm.benchmark import Benchmark, BenchmarkCase

cases = [BenchmarkCase(**row) for row in json.loads(
    Path('/tmp/git-rlm-fixture.cases.json').read_text()
)]
benchmark = Benchmark(Path('/tmp/git-rlm-fixture'))
results = benchmark.run_cases(cases)  # paid model calls
```

Correctness uses exact text after whitespace/case normalization. Questions request
short, exact answers; an answer containing extra explanations fails this grader.
Failures count as incorrect. The summary reports graded counts and accuracy beside
execution success. Existing `success` remains an execution-completion field for
compatibility, and the serialized report also names it `execution_success`.

Free-form `run_batch()` questions remain ungraded (`correct: null`). Their success
rate only says an answer was produced. Cost, token and time ratios do not establish
answer quality. Add a frozen answer key before comparing approaches on real repos.
