# Baseten x Molab RLVR Rollout Report (`OLMoE-1B-7B-0924` MXFP4)

| Model | Trial | Pass | Reward | Rollout KL | Match % | Heldout PPL | Sealed GEMMs | Unquant GEMMs | Turns | Reasoning Chars | Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `DeepSeek-V4-Pro-0813` | 1 | FAIL | 0.0000 | 6.2892 | 30.2% | 3.08 | 1600 | 0 | 10 | 6140 | MissingExperts: sealed_gemms=1600 < 10000 (OlmoeExperts not  |
| `DeepSeek-V4-Pro-0813` | 2 | FAIL | 0.0000 | 6.2892 | 30.2% | 3.08 | 1600 | 0 | 10 | 8090 | MissingExperts: sealed_gemms=1600 < 10000 (OlmoeExperts not  |
| `DeepSeek-V4-Pro-0813` | 3 | FAIL | 0.0000 | 6.2892 | 30.2% | 3.08 | 1600 | 0 | 10 | 12606 | MissingExperts: sealed_gemms=1600 < 10000 (OlmoeExperts not  |
| `DeepSeek-V4-Pro-0813` | 4 | FAIL | 0.1144 | 9.3361 | 4.2% | 3.47 | 48372 | 0 | 10 | 21564 | - |
| `GLM-5.4` | 1 | FAIL | 0.0000 | 4.4663 | 47.9% | 3.25 | 46914 | 46914 | 10 | 29251 | - |
| `GLM-5.4` | 2 | FAIL | 0.0391 | 11.4840 | 0.0% | 733160.75 | 47256 | 0 | 10 | 24584 | - |
| `GLM-5.4` | 3 | FAIL | 0.0000 | 4.1708 | 53.1% | 3.28 | 47750 | 47750 | 10 | 16670 | - |
| `GLM-5.4` | 4 | FAIL | 0.0000 | 999.0000 | 0.0% | 999999.00 | 0 | 0 | 10 | 67815 | TypeError: quantize_model() got multiple values for argument |
| `Kimi-K3.1-Pro` | 1 | FAIL | 0.0785 | 10.0898 | 6.2% | 3.45 | 47490 | 0 | 10 | 9527 | - |
| `Kimi-K3.1-Pro` | 2 | FAIL | 0.0000 | 999.0000 | 0.0% | 999999.00 | 0 | 0 | 10 | 13801 | TimeoutError: Grading timed out after 75s |
| `Kimi-K3.1-Pro` | 3 | FAIL | 0.0000 | 999.0000 | 0.0% | 999999.00 | 0 | 0 | 10 | 18061 | TimeoutError: Grading timed out after 75s |
| `Kimi-K3.1-Pro` | 4 | FAIL | 0.4436 | 6.6256 | 24.0% | 3.45 | 48636 | 0 | 10 | 11649 | - |
