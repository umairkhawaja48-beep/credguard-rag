"""Speed patch for the MC-Shapley step (does NOT change what is computed).
The repo's TokenSHAP calls vLLM once per leave-one-out prompt, one after another (about 200,000 calls in the
full run). This patch sends all leave-one-out prompts of one question to vLLM in one batch. The prompts, the chat
template, the greedy decoding and the post-processing are identical; only the scheduling differs.
Usage: python patch_batch_shap.py /path/to/Reliable-dRAG      (safe to run twice; it checks first)
"""
import sys
from pathlib import Path
REPO = Path(sys.argv[1]).resolve()

def patch(path, old, new, marker):
    s = Path(path).read_text()
    if marker in s:
        print("already patched:", Path(path).name); return
    assert s.count(old) == 1, f"{Path(path).name}: anchor not found exactly once: {old[:70]!r}"
    Path(path).write_text(s.replace(old, new)); print("patched:", Path(path).name)

# 1) VLLMModel.generate_batch (same template and post-processing as VLLMModel.__call__)
patch(REPO / "drag_llm_service/src/models/open_model.py",
 "    def restart(self):",
 '''    def generate_batch(self, prompts, chunk=128):
        """Same output as calling self(prompt); self.restart() for every prompt, but batched."""
        outs = []
        for i in range(0, len(prompts), chunk):
            texts = []
            for p in prompts[i:i + chunk]:
                if "inst" in self.model_handle.lower():
                    msgs = ([{"role": "system", "content": self.system_setting}] if self.system_setting else []) + [{"role": "user", "content": p}]
                    texts.append(self.tokenizer.apply_chat_template(msgs, tokenize=False))
                else:
                    texts.append((self.system_setting if self.system_setting else "") + p)
            res = self.model.generate(texts, sampling_params=self.config, use_tqdm=False)
            for r in res:
                t = r.outputs[0].text
                outs.append(t.replace("<|start_header_id|>", "").replace("<|end_header_id|>", "").replace("assistant", ""))
        return outs

    def restart(self):''', "def generate_batch")

# 2) LocalModel.generate_batch
patch(REPO / "drag_llm_service/src/mc_shap/base.py",
 '''        response = self.model(prompt)
        self.model.restart()
        return response
''',
 '''        response = self.model(prompt)
        self.model.restart()
        return response

    def generate_batch(self, prompts):
        return self.model.generate_batch(prompts)
''', "def generate_batch")

# 3) BaseSHAP: use the batch path when the model offers it
patch(REPO / "drag_llm_service/src/mc_shap/base.py",
 '''        responses = {}
        for idx, (combination, indexes) in enumerate(tqdm(all_combinations, desc="Processing combinations")):''',
 '''        responses = {}
        if hasattr(self.model, "generate_batch"):
            prompts = [self._prepare_combination_args(c, content)["prompt"] for c, _ in all_combinations]
            outs = self.model.generate_batch(prompts)
            for (combination, indexes), response in zip(all_combinations, outs):
                responses[self._get_combination_key(combination, indexes)] = (response, indexes)
            if self.progress_queue:
                self.progress_queue.put({'message': 'Processing', 'count': len(all_combinations), 'total': len(all_combinations)})
            return responses
        for idx, (combination, indexes) in enumerate(tqdm(all_combinations, desc="Processing combinations")):''',
 "if hasattr(self.model, \"generate_batch\")")
