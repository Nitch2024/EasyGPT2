# EasyGPT2
Modest python rewrite of [openai/gpt-2](https://github.com/openai/gpt-2) inspired by the awesome [karpathy/minGPT](https://github.com/karpathy/mingpt) and [jaymody/picoGPT](https://github.com/jaymody/picoGPT) but biased toward education.

1. This project has minimal dependencies (sys, json, struct and numpy). Tensorflow is not needed, so no need to deal with Conda or tensorflow lack of support for latest python versions.
2. Only one source file to make things linear and not be confused by code constructs or jumping through different files and functions. 
3. The code is not optimized for speed, size or any desirable engineering attribute. The code is meant to be read and understood easily. Numpy is used since naive custom matrix functions are too slow.
4. The code does not explain why the algorithm or attention mechanism works. This is not a "why" tutorial, it is more a "how" tutorial. The code shows each detailed step with less room for interpretation than a paper or diagram.
5. The trained data from [OpenAI original trained GPT2 data (gpt2-small 124M)](https://openaipublic.blob.core.windows.net/gpt-2/models) was pre-converted to a naive tensor format to eliminate the tensorflow dependency.
6. This tutorial has nothing about training the model. It just shows how to use the pre-trained model and apply it.

If you have any question, need any help or have any suggestion to improve this tutorial email me a cedrickgithub+easygpt2 (at) gmail.com

#### Setup

1. Download easygpt2.py and GetWeightsGPT2.py
2. Run GetWeightsGPT2.py once, it downloads [gpt2-small 124M](https://huggingface.co/openai-community/gpt2) from Hugging Face and converts it into a folder called data next to easygpt2.py
```
python GetWeightsGPT2.py
```
   
#### Usage in command line
```
python easygpt2.py "Alan Turing theorized that computers would one day become"
```

#### Result shown in the command line window
```
Input: Alan Turing theorized that computers would one day become
Tokens: [36235, 39141, 18765, 1143, 326, 9061, 561, 530, 1110, 1716]
Loading tensors
Generated tokens: [36235, 39141, 18765, 1143, 326, 9061, 561, 530, 1110, 1716, 262, 749, 3665, 8217, 319, 262, 5440, 13]
Output: Alan Turing theorized that computers would one day become the most powerful machines on the planet.
```

#### Faster versions

Both follow the same steps as easygpt2.py, only the way the computation runs changes.

* EasyGPT2-numba.py: the Python code where the loops are compiled to machine code by [numba](https://numba.pydata.org) the first time they run. It uses the same data folder.
```
pip install numba
python EasyGPT2-numba.py "Alan Turing theorized that computers would one day become"
```
* EasyGPT2_ggml.cpp: a C++ version using the [ggml](https://github.com/ggml-org/ggml) tensor library, which CMake downloads automatically. It needs CMake and a C++17 compiler. ConvertGPT2_ggml.py creates its own data_ggml folder, with the weight matrices transposed the way ggml expects them.
```
python ConvertGPT2_ggml.py
cmake -B build
cmake --build build --config Release
build\Release\EasyGPT2_ggml.exe "Alan Turing theorized that computers would one day become"
```

#### Overview

The code is broken down in 18 logical steps.
* Steps 1 to 7 transform the input text into tokens
* Steps 8 to 11 convert tokens into embeddings and load tensors for the model
* Steps 12 to 14 execute the model and decode a new token in a loop for the number of desired tokens.
* Steps 15 to 18 transform the new tokens into words

#### Preamble

The code use extensively array/list/string manipulation convenience provided by Python, so make sure you are comfortable with it.
* Creation [more here](https://www.w3schools.com/python/python_lists_comprehension.asp): myList = [i+1 for i in range(0,5)] will create a list with [1,2,3,4,5]
* Sliced list [more here](https://railsware.com/blog/indexing-and-slicing-for-lists-tuples-strings-sequential-types/): subList = myList[1:-2] will set subList to [2,3]
* Sub strings [more here](https://www.w3schools.com/python/python_strings_slicing.asp): subStr = str("mystring")[2:4] will set subStr to "st"




