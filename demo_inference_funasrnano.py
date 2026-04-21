import os
import time
from model import FunASRNano


def main():
    model_dir = "./models/Fun-ASR-Nano-2512"
    m, kwargs = FunASRNano.from_pretrained(model=model_dir, device="cuda:0")
    m: FunASRNano
    m.eval()
    print("m type is ", type(m))
    hotwords = ["不等式", "求函数", "化简", "已知函数", "集合", "打断一下", "设函数", "已知"]
    print("hotwords is ", hotwords)
    # kwargs["hotwords"] = hotwords
    wav_dir = "./audio_data_for_test"
    for filename in os.listdir(wav_dir):
        wav_path = os.path.join(wav_dir, filename)
        start = time.time()
        res = m.inference(
            data_in=[wav_path],
            hotwords=hotwords,
            **kwargs
        )
        elapsed = time.time() - start
        text = res[0][0]["text"]
        print(f"[{elapsed:.2f}s] {text}")


if __name__ == "__main__":
    main()
    