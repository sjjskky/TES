# Third-party notices

The root [MIT license](LICENSE) covers original contributions by the TES authors
and contributors. It does not replace licenses or copyright notices for
third-party code, including upstream code that TES has modified.

This repository incorporates code from the following projects:

| Directory | Upstream project | Upstream license | Local license text |
| --- | --- | --- | --- |
| `lavis/` | [Salesforce LAVIS](https://github.com/salesforce/LAVIS) | BSD-3-Clause | [lavis/LICENSE.txt](lavis/LICENSE.txt) |
| `llava/` | [LLaVA / LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) | Apache-2.0 | [llava/LICENSE](llava/LICENSE) |
| `lmms_eval/` | [LMMs-Lab lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) | MIT for the main evaluation pipeline; Apache-2.0 for added multimodal model and dataset code | [lmms_eval/LICENSE](lmms_eval/LICENSE) |

The Apache-2.0 license text is included in [llava/LICENSE](llava/LICENSE).
Existing file-level copyright, license and attribution notices, as well as
licenses for nested third-party components, remain applicable and must be
retained. This list identifies the major bundled projects and does not override
more specific notices in individual files or subdirectories.

The upstream license texts above were retrieved, without alteration, on
December 11, 2026 from:

- https://github.com/salesforce/LAVIS/blob/main/LICENSE.txt
- https://github.com/LLaVA-VL/LLaVA-NeXT/blob/main/LICENSE
- https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/LICENSE

Benchmark datasets and downloaded model weights are governed by their own
licenses and terms; the root MIT license does not grant rights to those assets.
