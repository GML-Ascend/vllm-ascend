from ais_bench.benchmark.models import VLLMCustomAPIChatStream

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr='vllm-api-stream-chat',
        path="/data_work/models/GLM-5.3-Flash-w8a8",
        model="glm53-mk34",
        request_rate=0,
        retry=2,
        trust_remote_code=True,
        host_ip="127.0.0.1",
        host_port=9200,
        max_out_len=1,
        batch_size=4,
        generation_kwargs=dict(
            temperature=0,
            ignore_eos=True,
        )
    )
]
