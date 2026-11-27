import os
import json
import struct
import urllib.request
import numpy as np

# Downloads GPT-2 from https://huggingface.co/openai-community/gpt2 and converts it to the simple files read by EasyGPT2_ggml.cpp in the data_ggml folder:
#   *.tensorbin   one file per tensor: number of dimensions (4 bytes), each dimension (4 bytes), then the values as float32
#   vocab.bpe     BPE merges, a first #version line then one pair per line in priority order
#   encoder.json  token string => token number
#   hparams.json  model sizes
#
# Usage: python ConvertGPT2_ggml.py

url = "https://huggingface.co/openai-community/gpt2/resolve/main/"
outFolder = "data_ggml"
os.makedirs(outFolder, exist_ok=True)

#1. Download the Hugging Face files, the model is 548MB so it is kept to skip the download next time
def Download( file_name, local_name ):
    if not os.path.exists(local_name):
        def Progress( blocks, block_size, total_size ): # called by urlretrieve after each block received
            print(f"Downloading {file_name} {min(100, blocks * block_size * 100 // total_size)}%", end="\r")
        urllib.request.urlretrieve(url + file_name, local_name + ".part", Progress) # named .part until complete, so an interrupted download is not taken for a cached file
        os.replace(local_name + ".part", local_name)
        print()

Download("model.safetensors", "gpt2.safetensors")
Download("config.json", os.path.join(outFolder, "config.json"))
Download("vocab.json", os.path.join(outFolder, "encoder.json")) # token string => token number, same file under another name
Download("merges.txt", os.path.join(outFolder, "vocab.bpe")) # BPE merges, same file under another name

#2. Model sizes
config = json.load(open(os.path.join(outFolder, "config.json"), "r"))
hparams = {
    "n_vocab": config["vocab_size"],   # 50257
    "n_ctx": config["n_positions"],    # 1024
    "n_embd": config["n_embd"],        # 768
    "n_head": config["n_head"],        # 12
    "n_layer": config["n_layer"],      # 12
}
json.dump(hparams, open(os.path.join(outFolder, "hparams.json"), "w"), indent=2)
os.remove(os.path.join(outFolder, "config.json"))

#3. Read the safetensors header
# The file starts with an 8 bytes integer giving the size of a json header,
# the header gives for each tensor its type, shape and position in the data that follows the header
modelFile = open("gpt2.safetensors", "rb")
headerSize = int.from_bytes(modelFile.read(8), byteorder='little')
header = json.loads(modelFile.read(headerSize))
dataStart = 8 + headerSize

def ReadTensor( name ):
    info = header[name] # {"dtype": "F32", "shape": [768, 2304], "data_offsets": [begin, end]}
    begin, end = info["data_offsets"]
    modelFile.seek(dataStart + begin)
    return np.frombuffer(modelFile.read(end - begin), dtype=np.float32).reshape(info["shape"])

#4. Write the tensors in the EasyGPT2 binary format
def SaveTensor( file_name, tensor ):
    tensor = np.ascontiguousarray(tensor) # rows one after the other
    with open(os.path.join(outFolder, file_name + ".tensorbin"), "wb") as outputFile:
        outputFile.write(struct.pack("<I", tensor.ndim)) # number of dimensions as 4 bytes little endian integer
        for d in tensor.shape:
            outputFile.write(struct.pack("<I", d)) # each dimension as 4 bytes little endian integer
        outputFile.write(tensor.tobytes()) # all the values as float32

# GPT-2 weight matrices are [inputs, outputs], used as np.matmul(x, w)
# ggml_mul_mat(w, x) multiplies x by w transposed, so they are saved transposed as [outputs, inputs]
n_layer, n_head, n_embd = hparams["n_layer"], hparams["n_head"], hparams["n_embd"]
head_dim = n_embd // n_head # 64

SaveTensor("wte", ReadTensor("wte.weight")) # 50257 token embeddings of size 768
SaveTensor("wpe", ReadTensor("wpe.weight")) # 1024 positional embeddings of size 768
SaveTensor("ln_f_g", ReadTensor("ln_f.weight")) # final normalization scale
SaveTensor("ln_f_b", ReadTensor("ln_f.bias")) # final normalization shift

for i in range(0, n_layer):
    print(f"Layer {i}", end="\r")
    layer = f"h.{i}."
    SaveTensor(f"layer{i}_ln_1_g", ReadTensor(layer + "ln_1.weight"))
    SaveTensor(f"layer{i}_ln_1_b", ReadTensor(layer + "ln_1.bias"))
    SaveTensor(f"layer{i}_ln_2_g", ReadTensor(layer + "ln_2.weight"))
    SaveTensor(f"layer{i}_ln_2_b", ReadTensor(layer + "ln_2.bias"))

    # c_attn holds q, k, v one after the other [768, 3*768], each split in n_head heads of 64 columns
    w = ReadTensor(layer + "attn.c_attn.weight")
    b = ReadTensor(layer + "attn.c_attn.bias")
    for j, qkv in enumerate(["q", "k", "v"]):
        for h in range(0, n_head):
            first = j * n_embd + h * head_dim
            SaveTensor(f"layer{i}_attn_c_attn_w_{qkv}_h{h}", w[:, first : first + head_dim].T) # [64, 768]
            SaveTensor(f"layer{i}_attn_c_attn_b_{qkv}_h{h}", b[first : first + head_dim]) # [64]
    SaveTensor(f"layer{i}_attn_c_proj_w", ReadTensor(layer + "attn.c_proj.weight").T) # [768, 768]
    SaveTensor(f"layer{i}_attn_c_proj_b", ReadTensor(layer + "attn.c_proj.bias"))

    SaveTensor(f"layer{i}_mlp_c_fc_w", ReadTensor(layer + "mlp.c_fc.weight").T) # [3072, 768]
    SaveTensor(f"layer{i}_mlp_c_fc_b", ReadTensor(layer + "mlp.c_fc.bias"))
    SaveTensor(f"layer{i}_mlp_c_proj_w", ReadTensor(layer + "mlp.c_proj.weight").T) # [768, 3072]
    SaveTensor(f"layer{i}_mlp_c_proj_b", ReadTensor(layer + "mlp.c_proj.bias"))

print(f"Saved {n_layer} layers to {outFolder}")
