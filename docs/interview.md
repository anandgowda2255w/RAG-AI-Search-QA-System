# Two-minute demo

**0:00–0:20** Open the keyless demo. “People need reliable policy answers across languages. Click Ask sample. Here are the 14 days and the exact source.”

**0:20–0:50** Ask 育児休業の提出期限と例外の承認者は？ “The deadline is within three days. The HR director approves exceptions. Notice the two citations. The workflow ID connects an English policy to a Japanese approval rule.” Open Evidence.

**0:50–1:10** Ask 育児休業の海外拠点の電話番号は？ “There is no phone number in the sources. The system declines to supply one. The local judge actually marked this correct refusal wrong.”

**1:10–1:35** Open Evaluation. “The locked synthetic test contains 80 questions. Japanese retrieval recall rose from 71.15% to 100% on 26 answerable questions. Shared identifiers help, so I would repeat this on less structured policies.”

**1:35–2:00** Show Grade and Performance. “A reviewer can check the judge, inspect timing and see estimated API spend. This run used no paid API. The optional model route is configurable, and private documents stay local.”

## Interview questions

1. **Why use a graph?** The deadline and approval rule live in different documents. Their common workflow ID supplies a reliable edge even across languages.
2. **How did you prevent leakage?** I grouped synthetic cases by topic, selected strategies on validation, locked the corpus and cases, and put the development split in CI. Templates still overlap.
3. **Why measure two retrieval metrics?** MRR rewards the first relevant passage. Recall checks whether both parts of a two-source answer are available.
4. **Why did you choose lexical expansion over E5?** E5 improved over BM25, but graph expansion retrieved more required passages here without model weights. I would reevaluate E5 for documents without IDs.
5. **Why skip reranking by default?** It added substantial CPU time and missed evidence the graph found. A reranker also cannot recover a candidate excluded upstream.
6. **What does faithfulness mean here?** I checked each quote and source against expected evidence. One literal quote was irrelevant. Paraphrases need separate entailment review.
7. **Can the judge replace a reviewer?** No. It missed a correct refusal and the three reviewed answers contain no human failures. I would collect balanced labels before relying on it.
8. **How do you resist prompt injection?** The service checks questions and passages, limits remote inputs and verifies generated claims. Pattern checks can miss attacks, so I keep the demo read-only.
9. **How do you avoid stale cached answers?** Cache keys include the workspace and a hash of the passages. Updating a document changes the key. Conversations with history bypass reuse.
10. **What happens during an outage?** Provider calls have bounded retries and the service can return extractive evidence. Missing evidence should trigger refusal. Traces distinguish failures from normal retrieval.

## The local-model upgrade

11. **Your benchmark said 100%. Why change anything?** It used templates and workflow numbers. I wrote ordinary policies and locked the questions first. The app answered only 11 of 39.
12. **Why not only embeddings?** They put the right sentence first for 29 of 34 development questions, but always return something. Knowing when nothing fits needed a second model, the gap to the runner-up and a threshold.
13. **What went wrong on the way?** With the models on, parental leave was answered with annual leave again. My regression tests caught it, and I added a check for the same thing with another qualifier.
14. **What did it cost?** About 135 ms per question instead of 3, 270 MB of models, and one more wrong answer in 50. The rules-only mode is still there.
