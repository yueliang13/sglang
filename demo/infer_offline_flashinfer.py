import sglang as sgl
from input_cases import build_prompts

model_path = "/home/liangyue/resource/models/Meta-Llama-3.1-8B-Instruct"


def main():
    llm = sgl.Engine(
        model_path=model_path,
        # log_level="critical",
        mem_fraction_static=0.7,
        tp_size=1,
        page_size=16,
        attention_backend="flashinfer",
        disable_cuda_graph=True,
        disable_piecewise_cuda_graph=True,
        disable_radix_cache=True,
        # disable_overlap_schedule=True,
    )

    prompts = build_prompts()

    sampling_params = {
        "temperature": 0.7,
        "max_new_tokens": 10,
    }

    outputs = llm.generate(prompts, sampling_params)

    for out in outputs:
        print("output: ", out["text"])

    llm.shutdown()


if __name__ == "__main__":
    main()
