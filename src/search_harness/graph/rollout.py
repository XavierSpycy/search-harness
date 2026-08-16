import asyncio
from typing import Any, Dict, List

from search_harness.graph.graph import Graph
from search_harness.graph.runner import Runner
from search_harness.graph.trace import Trajectory


async def rollout(
    graph: Graph,
    payloads: List[Dict[str, Any]],
    n_per_prompt: int = 1,
    max_iters: int = 15,
) -> List[List[Trajectory]]:
    tasks = []
    for payload in payloads:
        for _ in range(n_per_prompt):
            tasks.append(Runner(graph, max_iters=max_iters).run(dict(payload)))

    results = await asyncio.gather(*tasks)
    return [
        results[i * n_per_prompt:(i + 1) * n_per_prompt]
        for i in range(len(payloads))
    ]
