// wstring_convert is deprecated since C++17 but still the only standard UTF-8 <-> UTF-32 converter
#define _SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING

#include <codecvt>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

#include "json.hpp" // single file json library https://github.com/nlohmann/json (v3.12.0, MIT license), also includes string, vector, unordered_map, cmath, cstring, cstdint, clocale, stdexcept

#include "ggml.h"
#include "ggml-cpu.h"

using namespace std; // lets us write string, vector, cout... without the standard library prefix

int main(int argc, char* argv[])
{
    setlocale(LC_CTYPE, ""); // use the system locale so iswalpha knows non-ASCII letters
    wstring_convert<codecvt_utf8<char32_t>, char32_t> utf8; // equivalent of str.encode("utf-8") / bytes.decode("utf-8")

    //1. First get prompt from command line
    if (argc < 2)
    {
        cout << "Usage: EasyGPT2 \"your prompt\"" << endl;
        return 1;
    }
    u32string prompt = utf8.from_bytes(argv[1]);
    cout << "Input: " << argv[1] << endl;

    //2. Split by sequences of spaces/symbols/alpha. Retain prefix space for sequences of alpha or symbols. Alpha sequences can start with '
    // she'll abcd1234 abcd ##$%     abc    123 => ["she", "'ll", " abcd", "1234", " abcd", " ##$%", "    ", " abc", "   ", " 123"]
    enum CharType { Space, Alpha, Symbol };
    auto typeOf = [](char32_t c)
    {
        if (c == U' ')
        {
            return Space;
        }
        if (c <= WCHAR_MAX && iswalpha((wint_t)c)) // wchar_t is only 16 bits on Windows
        {
            return Alpha;
        }
        return Symbol;
    };

    vector<u32string> words;
    u32string word = U"";
    for (char32_t c : prompt)
    {
        bool typeChanged = !word.empty() && typeOf(c) != typeOf(word.back());
        bool apostropheThenAlpha = (word == U"'" && typeOf(c) == Alpha); // she'll => "she", "'ll"
        if (typeChanged && !apostropheThenAlpha) // current word is complete
        {
            if (typeOf(word.back()) == Space) // last space becomes the prefix of the next word
            {
                word.pop_back();
                if (!word.empty())
                {
                    words.push_back(word); // remaining spaces are a word on their own
                }
                word = U" ";
            }
            else
            {
                words.push_back(word);
                word = U"";
            }
        }
        word = word + c;
    }
    if (!word.empty())
    {
        words.push_back(word);
    }

    //3. Create byte to character mapping for readability and debugging ease
    char32_t mapping[256];
    for (int i = 0; i < 256; i++)
    {
        mapping[i] = (char32_t)i;
        if ((i <= 32) || (127 <= i && i <= 160) || (i == 173))
        {
            mapping[i] = (char32_t)(256 + i);
        }
    }

    //4. Convert possibly unicode text to UTF-8 bytes and map each byte to readable characters
    vector<u32string> tokens;
    for (const u32string& w : words)
    {
        u32string encoded = U"";
        for (unsigned char b : utf8.to_bytes(w))
        {
            encoded = encoded + mapping[b];
        }
        tokens.push_back(encoded);
    }

    //5. Prepare vocab file for BPE
    ifstream vocabFile("data_ggml/vocab.bpe");
    if (!vocabFile)
    {
        throw runtime_error("Cannot open data_ggml/vocab.bpe");
    }
    string versionLine, first, second;
    getline(vocabFile, versionLine); //Do not keep first line that contains #version: 0.2
    unordered_map<u32string, unordered_map<u32string, int>> vocabDict;
    for (int i = 0; vocabFile >> first >> second; i++) // each line is a pair separated by a space
    {
        vocabDict[utf8.from_bytes(first)][utf8.from_bytes(second)] = i;
    }

    //6. BPE merging using vocab file order as priority
    vector<u32string> MergedTokens;
    for (const u32string& t : tokens)
    {
        vector<u32string> l; //convert token in array of characters
        for (char32_t c : t)
        {
            l.push_back(u32string(1, c));
        }
        while (true)
        {
            int minRank = -1;
            int mergePos = -1;
            for (int i = 0; i < (int)l.size() - 1; i++)
            {
                auto pairs = vocabDict.find(l[i]);
                if (pairs != vocabDict.end() && pairs->second.count(l[i + 1]))
                {
                    int rank = pairs->second[l[i + 1]];
                    if (rank < minRank || mergePos == -1) // find the merge opportunity with lowest rank
                    {
                        mergePos = i;
                        minRank = rank;
                    }
                }
            }

            if (mergePos == -1)
            {
                break; // did not find any merge opportunities so we are done
            }

            l[mergePos] = l[mergePos] + l[mergePos + 1];
            l.erase(l.begin() + mergePos + 1);
        }

        for (const u32string& p : l)
        {
            MergedTokens.push_back(p);
        }
    }

    //7. Convert token into numerical values 50257 values in vocabulary
    ifstream encoderFile("data_ggml/encoder.json");
    if (!encoderFile)
    {
        throw runtime_error("Cannot open data_ggml/encoder.json");
    }
    nlohmann::json encoderJson = nlohmann::json::parse(encoderFile); // keys are UTF-8 strings
    vector<int> Values;
    for (const u32string& t : MergedTokens)
    {
        string key = utf8.to_bytes(t);
        if (!encoderJson.contains(key))
        {
            throw runtime_error("Token not in encoder.json: " + key);
        }
        Values.push_back(encoderJson[key].get<int>());
    }
    cout << "Tokens: [";
    for (size_t i = 0; i < Values.size(); i++)
    {
        cout << (i > 0 ? ", " : "") << Values[i];
    }
    cout << "]" << endl;

    //8. Read model parameters
    ifstream paramsFile("data_ggml/hparams.json"); // n_vocab=50257, n_ctx=1024, n_embd=768, n_head=12, n_layer=12
    if (!paramsFile)
    {
        throw runtime_error("Cannot open data_ggml/hparams.json");
    }
    nlohmann::json ParamsJson = nlohmann::json::parse(paramsFile);
    int n_layer = ParamsJson["n_layer"].get<int>();
    int n_head = ParamsJson["n_head"].get<int>();

    //9. Load coefficients
    // ggml stores tensors inside a context, a single memory block. This one is sized to hold every tensor of the data_ggml folder
    size_t weightsSize = 0;
    for (const auto& file : filesystem::directory_iterator("data_ggml"))
    {
        if (file.path().extension() == ".tensorbin")
        {
            weightsSize += file.file_size() + ggml_tensor_overhead() + GGML_MEM_ALIGN;
        }
    }
    ggml_context* weights = ggml_init({ weightsSize, nullptr, false }); // mem_size, mem_buffer (nullptr: let ggml allocate), no_alloc

    // the weight matrices of data_ggml are already transposed by ConvertGGML.py, since ggml_mul_mat(w, x) multiplies x by w transposed
    auto LoadTensor = [&](const string& file_name) // Custom naive binary tensor format
    {
        ifstream inputFile("data_ggml/" + file_name + ".tensorbin", ios::binary); // open file as binary
        if (!inputFile)
        {
            throw runtime_error("Cannot open data_ggml/" + file_name + ".tensorbin");
        }
        // the file is little endian, same as x86 and ARM, so values can be read directly into memory
        uint32_t dims = 0;
        inputFile.read(reinterpret_cast<char*>(&dims), 4); // read number of dimensions as the first 4 bytes integer in the file
        uint32_t dimensions[2] = { 1, 1 }; // [rows, cols], a vector is a matrix of 1 row
        inputFile.read(reinterpret_cast<char*>(dimensions + 2 - dims), dims * 4); // each dimension read from the file as 4 byte integer, a vector only fills cols
        ggml_tensor* tensor = ggml_new_tensor_2d(weights, GGML_TYPE_F32, dimensions[1], dimensions[0]); // numpy [rows, cols] => ggml [cols, rows], same memory layout
        inputFile.read(reinterpret_cast<char*>(tensor->data), ggml_nbytes(tensor)); // read all the file data left as floats
        if (!inputFile)
        {
            throw runtime_error("Truncated tensor " + file_name);
        }
        return tensor;
    };

    cout << "Loading tensors" << endl;
    ggml_tensor* wte = LoadTensor("wte"); //Tokens Embeddings 50257 possible vectors of size 768
    ggml_tensor* wpe = LoadTensor("wpe"); //Positional Embeddings 1024 possible vectors of size 768
    int n_embd = (int)wte->ne[0];
    int n_vocab = (int)wte->ne[1];
    float* wteData = (float*)wte->data;
    float* wpeData = (float*)wpe->data;

    //10. Convert tokens into embeddings 768 columns, number of rows is the number of tokens, each row is the sum of token and positional embeddings
    vector<float> Embeddings; // rows one after the other
    for (size_t i = 0; i < Values.size(); i++)
    {
        for (int j = 0; j < n_embd; j++)
        {
            Embeddings.push_back(wteData[Values[i] * n_embd + j] + wpeData[i * n_embd + j]);
        }
    }

    //11. Load transformer model
    vector<vector<vector<ggml_tensor*>>> attn_c_attn_b(n_layer, vector<vector<ggml_tensor*>>(3));
    vector<vector<vector<ggml_tensor*>>> attn_c_attn_w(n_layer, vector<vector<ggml_tensor*>>(3));
    const string qkv_names[3] = {"q", "k", "v"};
    for (int i = 0; i < n_layer; i++) // model has n_layer layers
    {
        for (int j = 0; j < 3; j++) // each layer has 3 pieces q, k, v
        {
            for (int h = 0; h < n_head; h++)
            {
                string suffix = qkv_names[j] + "_h" + to_string(h);
                attn_c_attn_b[i][j].push_back(LoadTensor("layer" + to_string(i) + "_attn_c_attn_b_" + suffix)); // n_head vectors of dimension n_embd/n_head
                attn_c_attn_w[i][j].push_back(LoadTensor("layer" + to_string(i) + "_attn_c_attn_w_" + suffix)); // n_head matrices of dimension n_embd x n_embd/n_head
            }
        }
    }
    vector<ggml_tensor*> attn_c_proj_b, attn_c_proj_w, ln_1_b, ln_1_g, ln_2_b, ln_2_g, mlp_c_fc_b, mlp_c_fc_w, mlp_c_proj_b, mlp_c_proj_w;
    for (int i = 0; i < n_layer; i++)
    {
        string layer = "layer" + to_string(i);
        attn_c_proj_b.push_back(LoadTensor(layer + "_attn_c_proj_b")); // vector of dimension n_embd
        attn_c_proj_w.push_back(LoadTensor(layer + "_attn_c_proj_w")); // matrix of dimension n_embd x n_embd
        ln_1_b.push_back(LoadTensor(layer + "_ln_1_b")); // vector of dimension n_embd
        ln_1_g.push_back(LoadTensor(layer + "_ln_1_g")); // vector of dimension n_embd
        ln_2_b.push_back(LoadTensor(layer + "_ln_2_b")); // vector of dimension n_embd
        ln_2_g.push_back(LoadTensor(layer + "_ln_2_g")); // vector of dimension n_embd
        mlp_c_fc_b.push_back(LoadTensor(layer + "_mlp_c_fc_b")); // vector of dimension 4*n_embd
        mlp_c_fc_w.push_back(LoadTensor(layer + "_mlp_c_fc_w")); // matrix of dimension n_embd x 4*n_embd
        mlp_c_proj_b.push_back(LoadTensor(layer + "_mlp_c_proj_b")); // vector of dimension n_embd
        mlp_c_proj_w.push_back(LoadTensor(layer + "_mlp_c_proj_w")); // matrix of dimension 4*n_embd x n_embd
    }
    ggml_tensor* ln_f_b = LoadTensor("ln_f_b"); // vector of dimension n_embd
    ggml_tensor* ln_f_g = LoadTensor("ln_f_g"); // vector of dimension n_embd

    //12. Apply Neural Network aka Buzz Word Transformer
    // Each ggml_xxx call below only adds an operation to the graph, nothing is computed until ggml_graph_compute_with_ctx
    // Rows are broadcast like numpy: a [1, n_seq] or [n_embd] tensor is repeated to match a [n_embd, n_seq] one
    auto normalize_scale_shift = [](ggml_context* ctx, ggml_tensor* x, ggml_tensor* g, ggml_tensor* b, float eps = 1e-5f) // x dim nb_tokens x n_embd, g dim n_embd, b dim n_embd
    {
        // ggml_norm() exists but divides the variance by n instead of n-1 and puts eps inside the square root, so the Python formula is written out
        ggml_tensor* delta = ggml_sub(ctx, x, ggml_mean(ctx, x)); // difference of each value with the average of its row
        ggml_tensor* variance = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, delta)), 1.0f / (x->ne[0] - 1)); // sum of squared differences of each row / (n-1)
        ggml_tensor* stdDev = ggml_scale_bias(ctx, ggml_sqrt(ctx, variance), 1.0f, eps); // sqrt(variance) + eps to reduce risk of division by 0
        return ggml_add(ctx, ggml_mul(ctx, ggml_div(ctx, delta, stdDev), g), b); // g * (x - mean) / stdDev + b
    };
    auto linear = [](ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) // np.matmul(x, w) + b
    {
        return ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
    };

    // context for the graph and the intermediate results of a pass, 256MB is enough for about 200 tokens
    ggml_context* ctx = ggml_init({ (size_t)256 * 1024 * 1024, nullptr, false });
    for (int outputTokens = 0; outputTokens < 8; outputTokens++)
    {
        ggml_reset(ctx); // forget the tensors of the previous pass, keep the memory
        int n_seq = (int)(Embeddings.size() / n_embd);
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_seq); // input sequence number of [n_seq, n_embd]
        memcpy(x->data, Embeddings.data(), ggml_nbytes(x));

        for (int layer = 0; layer < n_layer; layer++)
        {
            // multi-head causal self attention
            ggml_tensor* xn = normalize_scale_shift(ctx, x, ln_1_g[layer], ln_1_b[layer]);
            ggml_tensor* temp = nullptr; //concatenated result of all heads
            for (int head = 0; head < n_head; head++)
            {
                // qkv projection
                ggml_tensor* q = linear(ctx, xn, attn_c_attn_w[layer][0][head], attn_c_attn_b[layer][0][head]); // [n_seq, n_embd] -> [n_seq, n_embd/n_head]
                ggml_tensor* k = linear(ctx, xn, attn_c_attn_w[layer][1][head], attn_c_attn_b[layer][1][head]); // [n_seq, n_embd] -> [n_seq, n_embd/n_head]
                ggml_tensor* v = linear(ctx, xn, attn_c_attn_w[layer][2][head], attn_c_attn_b[layer][2][head]); // [n_seq, n_embd] -> [n_seq, n_embd/n_head]
                ggml_tensor* qkt = ggml_mul_mat(ctx, k, q); // q.Transpose(k): dot product of each row of q with each row of k [n_seq, n_seq]
                qkt = ggml_scale(ctx, qkt, 1 / sqrt((float)q->ne[0]));
                // softmax and mask
                qkt = ggml_diag_mask_inf(ctx, qkt, 0); // values after the diagonal become -infinity so the softmax turns them into 0
                qkt = ggml_soft_max(ctx, qkt); // softmax of each row
                ggml_tensor* attention = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), qkt); // for this head attention is q.Transpose(k).v [n_seq, n_embd/n_head]
                temp = (head == 0) ? attention : ggml_concat(ctx, temp, attention, 0); // concatenate attention heads side by side
            }
            temp = linear(ctx, temp, attn_c_proj_w[layer], attn_c_proj_b[layer]); // [n_seq, n_embd] -> [n_seq, n_embd]
            x = ggml_add(ctx, x, temp);

            // position-wise feed forward network
            xn = normalize_scale_shift(ctx, x, ln_2_g[layer], ln_2_b[layer]);
            temp = linear(ctx, xn, mlp_c_fc_w[layer], mlp_c_fc_b[layer]); // widen / [n_seq, n_embd] -> [n_seq, 4*n_embd]
            temp = ggml_gelu(ctx, temp); // same tanh formula as the Python version https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html
            temp = linear(ctx, temp, mlp_c_proj_w[layer], mlp_c_proj_b[layer]); // shrink / [n_seq, 4*n_embd] -> [n_seq, n_embd]
            x = ggml_add(ctx, x, temp);
        }

        x = normalize_scale_shift(ctx, x, ln_f_g, ln_f_b);

        //13. REVERSE OF STEP 9 CONVERT EMBEDDING INTO TOKEN BY FINDING THE VALUE WITH MAXIMUM MATCH
        ggml_tensor* last = ggml_view_2d(ctx, x, n_embd, 1, x->nb[1], (n_seq - 1) * x->nb[1]); // last row of x [1, n_embd]
        ggml_tensor* output = ggml_mul_mat(ctx, wte, last); //LAST NEW EMBEDDING DOT PRODUCT WITH ALL EMBEDDINGS TO FIND BEST FIT [1, n_vocab]

        // compute the whole graph, everything above was only a description of the operations
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, 8192, false); // 8192 operations max, the default 2048 is too small for 12 layers of 12 heads
        ggml_build_forward_expand(graph, output);
        ggml_graph_compute_with_ctx(ctx, graph, (int)thread::hardware_concurrency()); // use every CPU core

        float* outputData = (float*)output->data;
        int next_value = 0;
        for (int i = 1; i < n_vocab; i++) // FINDING INDEX OF MAXIMUM VALUE EQUIVALENT OF np.argmax
        {
            if (outputData[next_value] < outputData[i])
            {
                next_value = i;
            }
        }

        //14. Update Embeddings
        Values.push_back(next_value);
        string text = "Generated tokens: ["; // last 7 tokens fit in 80 columns
        for (size_t i = Values.size() - min(Values.size(), (size_t)7); i < Values.size(); i++)
        {
            text += to_string(Values[i]) + (i + 1 < Values.size() ? ", " : "]");
        }
        text.resize(79, ' '); // spaces erase the end of a longer previous line
        cout << text << "\r" << flush;
        // Same as the Python version: uses position len(Values), not len(Values)-1
        if ((int64_t)Values.size() >= wpe->ne[1])
        {
            throw runtime_error("Context length exceeded");
        }
        for (int j = 0; j < n_embd; j++) // add new embedding as row at the end of previous embeddings
        {
            Embeddings.push_back(wteData[next_value * n_embd + j] + wpeData[Values.size() * n_embd + j]);
        }
    }

    //15. CREATE DICTIONNARY BY INT TO REVERSE OF STEP 7
    unordered_map<int, u32string> decoder;
    for (const auto& item : encoderJson.items())
    {
        decoder[item.value().get<int>()] = utf8.from_bytes(item.key());
    }

    //16. REVERSE OF STEP 7 DECODE NUMBER
    vector<u32string> decoded;
    for (int v : Values)
    {
        decoded.push_back(decoder[v]);
    }

    //17. CREATE INVERSE TABLE OF STEP 3
    unordered_map<char32_t, unsigned char> reversemapping;
    for (int i = 0; i < 256; i++)
    {
        reversemapping[mapping[i]] = (unsigned char)i;
    }

    //18. REVERSE OF STEP 4
    string inverseDecoded; // UTF-8 bytes, printed as is
    for (const u32string& token : decoded)
    {
        for (char32_t b : token)
        {
            inverseDecoded += (char)reversemapping.at(b);
        }
    }
    cout << endl << "Output: " << inverseDecoded << endl; // on the line after the generated tokens
    return 0;
}
