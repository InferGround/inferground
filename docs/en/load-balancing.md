# Load balancing across servers

One InferGround server spreads requests over the data-parallel ranks of its node by itself. To serve
from several nodes, put a load balancer in front of the servers. A load-aware balancer reads each
server's `/metrics` and sends each request where it will start soonest. This page lists the metrics
such a balancer needs, shows how to plug in existing schedulers, and comes with a small example router.

## 1. The metrics a balancer reads

Every server exposes, per data-parallel rank (label `engine`), the requests waiting and running, the
share of KV cache in use, and the prefix cache's lookups and hits (0 while the cache is off). With
the default `--metrics-compat vllm` they are also exposed under vLLM's names. The full list is in
[Health checks and metrics](metrics.md#23-load-and-cache-of-each-rank-and-other-servers-names).

| What a balancer wants | Metric (vLLM name) | How to combine the ranks |
|---|---|---|
| Requests that will start late | `vllm:num_requests_waiting` | sum |
| Requests in progress | `vllm:num_requests_running` | sum |
| Room for more context | `vllm:kv_cache_usage_perc` (0 to 1) | the largest |
| Page layout, for prefix-affinity scoring | `vllm:cache_config_info{block_size,num_gpu_blocks}` | one sample per rank |

## 2. Existing schedulers

**llm-d router and the Gateway API Inference Extension.** Their built-in vLLM configuration reads the
names above, and it is the default engine type. Label the server pods with the engine type and point
the InferencePool at them; no metric names need to be configured:

```yaml
apiVersion: inference.networking.k8s.io/v1
kind: InferencePool
metadata:
  name: inferground
spec:
  targetPorts:
    - number: 30000
  selector:
    matchLabels:
      app: inferground
  endpointPickerRef:
    name: inferground-epp   # the endpoint picker's Service
    port:
      number: 9002
---
# In the server Deployment's pod template:
metadata:
  labels:
    app: inferground
    llm-d.ai/engine-type: vllm
```

The scheduler sums the waiting and running requests over the `engine` samples of a pod and takes the
largest KV use (by default it avoids pods above 0.8). This configuration is given as an example and
has not been run on Kubernetes by the InferGround project.

**SGLang's router.** Start the servers with `--metrics-compat vllm,sglang` to add SGLang's names
(`sglang:num_queue_reqs`, `sglang:num_running_reqs`, `sglang:token_usage`, with the label `dp_rank`).

## 3. The example router

[`examples/lb/min_router.py`](../../examples/lb/min_router.py) is a router of about 300 lines that uses
only the Python standard library. It scrapes every server's `/metrics` each 200 ms. Each request goes to
the server with the fewest waiting requests, counting the requests the router sent since the last scrape,
among the servers whose fullest rank uses less than 90 % of its KV cache. With `--prefix-affinity`,
requests whose prompts start with the same text prefer the same server, so that server's prefix cache
serves them, unless it has more than 4 requests waiting beyond the least loaded server. Streamed
responses are passed through as they arrive. `GET /router/state` shows what the router last read.

```bash
python3 examples/lb/min_router.py --port 8000 \
  --backend http://node-a:30000 --backend http://node-b:30000 --prefix-affinity
```

Clients then send their requests to port 8000 as they would to a server. `--policy round-robin` turns
the load awareness off, for comparison. `python3 examples/lb/min_router.py --self-test` checks the
router without any server.

### A run on the CPU mock

To show the effect without GPUs, two servers ran with the CPU mock backend
(`--features model-mock,hw-b200x8`, the weights in `crates/inferground-backend/fixtures/mock-weights`),
both at 10 ms per token, one with 8 request slots (`[scheduler] max_running = 8`) and one with 64. A
client kept 48 streaming chat requests in flight, 480 requests in all, each with a prompt of 64 to 256
characters and 64 output tokens. Two runs per policy gave the same figures within 7 %; the table shows
the first.

| Policy | Time to first token p50 | p90 | Request time p90 | Output chunks per second |
|---|---|---|---|---|
| `round-robin` | 0.024 s | 2.61 s | 3.26 s | 1,470 |
| `least-waiting` (default) | 0.018 s | 1.29 s | 1.93 s | 2,774 |

Round robin gave the small server half the requests, so they queued there while the large one had
free slots. The mock simulates timing only; on GPUs the gain depends on how uneven the servers' load
is.
