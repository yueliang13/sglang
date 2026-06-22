import sglang as sgl
from prompt import prompt_example

model_path = "/home/liangyue/resource/models/Meta-Llama-3.1-8B-Instruct"

def main():
    llm = sgl.Engine(
        model_path=model_path,
        log_level="critical",
        mem_fraction_static=0.7,
        tp_size=1,
        page_size=16,
        attention_backend="sparseflashinfer",
        disable_cuda_graph=True,
        disable_piecewise_cuda_graph=True,
        enable_hisparse=True,
        disable_radix_cache=True,
        # disable_overlap_schedule=True,
        hisparse_config='{"algorithm":"quest_headwise","optimal":true,"top_k":1440,"device_buffer_size":1440,"page_size":16,"sink_page_num":8}'
        )

    prompts = [
        prompt_example + 
        "Hello, introduce yourself briefly."
    ]

    sampling_params = {
        "temperature": 0.7,
        "max_new_tokens": 128,
    }

    outputs = llm.generate(prompts, sampling_params)

    for out in outputs:
        print("output: ", out["text"])

    llm.shutdown()

if __name__ == "__main__":
    main()
