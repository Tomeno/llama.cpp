// lod-gen: greedy generation over a set of prompts, with dense attention and with one or more
// Level-of-Detail settings, for retrieval tests (passkey, needle in a haystack, ...).
//
// The model is loaded once; every setting gets its own context, and the memory is cleared before
// every prompt (LoD supports one sequence that starts at position 0).
//
// Environment:
//   LOD_GEN_TASKS  JSONL input, one object per line: {"id": ..., "prompt": "...", "answer": "..."}
//   LOD_GEN_SPECS  settings separated by ';' ("0" = dense attention), default "0;1"
//   LOD_GEN_OUT    JSONL output (default: stdout), one line per (setting, task)
//   LOD_GEN_N      maximum new tokens (default 24); generation stops at a newline after the first
//                  non-space token
//
// Use -c for the context size, -ub <= the LoD chunk size (256) and -fa on.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static void set_env(const char * k, const char * v) { if (v) { setenv(k, v, 1); } else { unsetenv(k); } }

static std::vector<std::string> split(const std::string & s, char c) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, c)) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.warmup = false;

    const char * tasks_path = std::getenv("LOD_GEN_TASKS");
    if (!tasks_path) {
        LOG_ERR("set LOD_GEN_TASKS\n");
        return 1;
    }
    const std::vector<std::string> specs = split(std::getenv("LOD_GEN_SPECS") ? std::getenv("LOD_GEN_SPECS") : "0;1", ';');
    const int n_new = std::getenv("LOD_GEN_N") ? std::atoi(std::getenv("LOD_GEN_N")) : 24;
    // decode speed: after the answer, decode this many more greedy tokens without stopping
    const int n_bench = std::getenv("LOD_GEN_BENCH") ? std::atoi(std::getenv("LOD_GEN_BENCH")) : 0;
    FILE * fout = stdout;
    if (const char * p = std::getenv("LOD_GEN_OUT")) {
        fout = std::fopen(p, "a");
        if (!fout) {
            LOG_ERR("cannot open %s\n", p);
            return 1;
        }
    }

    std::vector<json> tasks;
    {
        std::ifstream f(tasks_path);
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty()) {
                tasks.push_back(json::parse(line));
            }
        }
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    // the model, with a throwaway dense context
    set_env("LLAMA_LOD", nullptr);
    const auto n_ctx_req = params.n_ctx;
    params.n_ctx = 512;
    auto init = common_init_from_params(params);
    params.n_ctx = n_ctx_req;
    llama_model * model = init->model();
    if (!model) {
        LOG_ERR("failed to load the model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    for (const auto & spec : specs) {
        set_env("LLAMA_LOD", spec == "0" ? nullptr : spec.c_str());
        llama_context * ctx = llama_init_from_model(model, common_context_params_to_llama(params));
        set_env("LLAMA_LOD", nullptr);
        if (!ctx) {
            LOG_ERR("failed to create a context for '%s'\n", spec.c_str());
            return 1;
        }
        const int n_ctx   = (int) llama_n_ctx(ctx);
        const int n_batch = (int) llama_n_batch(ctx);
        int n_ok = 0, n_done = 0;

        for (const auto & task : tasks) {
            const std::string prompt = task.at("prompt").get<std::string>();
            const std::string answer = task.value("answer", std::string());
            std::vector<llama_token> toks = common_tokenize(ctx, prompt, llama_vocab_get_add_bos(vocab), true);
            if ((int) toks.size() + n_new > n_ctx) {
                LOG_ERR("task %s: %zu tokens do not fit in %d\n", task.value("id", json()).dump().c_str(), toks.size(), n_ctx);
                continue;
            }
            llama_memory_clear(llama_get_memory(ctx), true);
            const auto t0 = std::chrono::steady_clock::now();

            bool ok = true;
            for (int i0 = 0; i0 < (int) toks.size(); i0 += n_batch) {
                const int n = std::min(n_batch, (int) toks.size() - i0);
                common_batch batch(ctx);
                for (int i = 0; i < n; ++i) {
                    batch.add(toks[i0 + i], i0 + i, 0, i0 + i == (int) toks.size() - 1);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                LOG_ERR("decode failed\n");
                return 1;
            }
            const auto t1 = std::chrono::steady_clock::now();

            // greedy generation; logprob of the answer's first non-blank token at its step, if the output matches up to there
            std::string out;
            double lp_answer = NAN;
            int pos = (int) toks.size();
            std::vector<llama_token> ans_toks;
            if (!answer.empty()) {
                // tokenize the answer as it would continue the prompt (with a leading space)
                ans_toks = common_tokenize(ctx, " " + answer, false, true);
            }
            size_t ans_k = 0;
            while (ans_k < ans_toks.size() && common_token_to_piece(ctx, ans_toks[ans_k]).find_first_not_of(" \t\n") == std::string::npos) {
                ans_k++;
            }
            bool on_answer = true;
            for (int step = 0; step < n_new; ++step) {
                const float * logits = llama_get_logits_ith(ctx, -1);
                int best = 0;
                for (int v = 1; v < n_vocab; ++v) {
                    if (logits[v] > logits[best]) { best = v; }
                }
                if (on_answer && (size_t) step == ans_k && ans_k < ans_toks.size()) {
                    double mx = logits[best], s = 0;
                    for (int v = 0; v < n_vocab; ++v) { s += std::exp(logits[v] - mx); }
                    lp_answer = logits[ans_toks[ans_k]] - mx - std::log(s);
                }
                if ((size_t) step < ans_k && best != ans_toks[step]) {
                    on_answer = false;
                }
                if (llama_vocab_is_eog(vocab, best)) {
                    break;
                }
                const std::string piece = common_token_to_piece(ctx, best);
                const bool started = out.find_first_not_of(" \t\n") != std::string::npos;
                if (started && piece.find('\n') != std::string::npos) {
                    break;
                }
                out += piece;
                common_batch batch(ctx);
                batch.add(best, pos++, 0, true);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    LOG_ERR("decode failed\n");
                    return 1;
                }
            }
            const auto t2 = std::chrono::steady_clock::now();
            double tg_tps = NAN;
            std::vector<llama_token> bench_toks;
            std::vector<double> tg_win; // tokens/s of every 64 bench tokens
            if (n_bench > 0 && pos + n_bench <= n_ctx) {
                const auto t3 = std::chrono::steady_clock::now();
                auto tw = t3;
                for (int step = 0; step < n_bench; ++step) {
                    const float * logits = llama_get_logits_ith(ctx, -1);
                    int best = 0;
                    for (int v = 1; v < n_vocab; ++v) {
                        if (logits[v] > logits[best]) { best = v; }
                    }
                    bench_toks.push_back(best);
                    common_batch batch(ctx);
                    batch.add(best, pos++, 0, true);
                    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                        LOG_ERR("decode failed\n");
                        return 1;
                    }
                    if ((step + 1) % 64 == 0) {
                        const auto now = std::chrono::steady_clock::now();
                        tg_win.push_back(64.0 / std::chrono::duration<double>(now - tw).count());
                        tw = now;
                    }
                }
                tg_tps = n_bench / std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();
            }

            const bool correct = !answer.empty() && out.find(answer) != std::string::npos;
            n_ok += correct;
            n_done += 1;
            json rec = {
                { "spec", spec }, { "id", task.value("id", json()) }, { "n_prompt", toks.size() },
                { "answer", answer }, { "output", out }, { "correct", correct }, { "lp_answer", lp_answer },
                { "t_prompt", std::chrono::duration<double>(t1 - t0).count() },
                { "t_gen", std::chrono::duration<double>(t2 - t1).count() },
                { "tg_tps", tg_tps }, { "tg_win", tg_win }, { "bench_tokens", bench_toks },
            };
            for (auto it = task.begin(); it != task.end(); ++it) {
                if (it.key() != "prompt" && !rec.contains(it.key())) {
                    rec[it.key()] = it.value();
                }
            }
            std::fprintf(fout, "%s\n", rec.dump().c_str());
            std::fflush(fout);
            LOG_INF("[%s] %s: %d/%d correct (%.1f s prompt)\n", spec.c_str(), task.value("id", json()).dump().c_str(),
                    n_ok, n_done, std::chrono::duration<double>(t1 - t0).count());
        }
        LOG_INF("spec '%s': %d / %d correct\n", spec.c_str(), n_ok, n_done);
        llama_free(ctx);
    }

    if (fout != stdout) {
        std::fclose(fout);
    }
    init.reset();
    llama_backend_free();
    return 0;
}
