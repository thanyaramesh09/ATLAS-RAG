# Portfolio recording outline (3:40)

This is a recording plan, not a recorded video.

1. **0:00–0:30:** Introduce AtlasRAG and show API/backend health, indexed corpus, and provider mode. Explain that offline mode does not use a hosted LLM.
2. **0:30–1:00:** Open Documents tab. Upload a new Markdown policy. Show section metadata, reindex using semantic chunking, and inspect the duplicate report.
3. **1:00–1:45:** Ask “What does E_UPLOAD_413 mean and what is the gateway upload limit?” Click the citations and show the support and engineering evidence with relevance.
4. **1:45–2:10:** Ask “What is the CEO's personal mobile phone number?” Show the insufficient-evidence status rather than a fabricated response.
5. **2:10–2:40:** Run `python -m scripts.verify_demo`, a labeled mock that deliberately proposes 99 leave days while the source says 20. Show rejection, no unsupported answer, and the failed citation check.
6. **2:40–3:15:** Toggle hybrid vs dense-only comparison. Show retrieved chunks and explain RRF. Do not claim a general performance improvement from the bundled offline baseline.
7. **3:15–3:40:** Show Evaluation tab, the 60-case report, and explain what actual metrics mean. End with the OpenAI hosted evaluation and production hardening roadmap.
