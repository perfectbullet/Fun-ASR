import os
import time
from model import FunASRNano


def main():
    hotwords = []
    with open("math_keywords_weighted.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            hotwords.append(line)
    print("hotwords is ", hotwords)              
    model_dir = "./models/Fun-ASR-Nano-2512"
    m, kwargs = FunASRNano.from_pretrained(model=model_dir, device="cuda:0")
    m: FunASRNano
    m.eval()
    print("m type is ", type(m))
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
    