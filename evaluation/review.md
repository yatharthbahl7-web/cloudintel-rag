# Eight-question evaluation review

The original notebook saved the final answer and source categories. Its two CSV files remain the historical baseline. A live replay used the original system and human prompts, retrieval parameters, ASCII-only validator, model, temperature and output limit. Each of the four historical false fallbacks recurred. The original raw responses were never recorded, so the replay establishes a reproducible cause, without recovering the original provider messages.

| Question | Evidence selected by MMR | Original-prompt replay | Corrected run and passage review |
|---|---|---|---|
| What is Amazon S3? | S3 guide chunk 1 and whitepaper PDF p. 149 describe object storage. | Finished normally with `【1†L1-L7】` and `【4†L1-L7】`. The regex found zero references. | Answered. References 1 and 4 support the definition, use cases and access controls. |
| What are the different Amazon S3 storage classes? | Whitepaper PDF p. 150 lists six examples in the retrieved excerpt. | Finished normally with `【1†L1-L9】`. The regex found zero references. | Answered. Reference 1 names all six. Some explanatory details about access speed and zone placement extend beyond that excerpt. The list is partial. |
| What is Amazon EC2? | Two chunks on PDF p. 44 contain the definition and scaling details. One other result is a table-of-contents entry. | Finished normally with line-style references to 1 and 4. The regex found zero references. | Answered. Reference 4 supports resizable compute and resource control. Some scaling and payment details are in another retrieved chunk and lack full support in the cited passage. |
| What is AWS Lambda used for? | PDF p. 49 directly describes execution, triggers and billing. | Finished normally with `【1】`. The regex found zero references. | Answered. Reference 1 supports serverless execution, calling patterns and compute-time billing. |
| How does Netflix use AWS infrastructure? | Netflix case-study chunks 5 and 6 describe provisioning, global streaming and analytics. | This time the model used `【1】` and `【3】`. The historical notebook run had accepted this answer. | Answered. Both cited case-study excerpts support the main claims. |
| What are the benefits of cloud computing? | Whitepaper PDF pp. 12–13 cover on-demand access, scaling, agility, cost and reach. | ASCII citations passed the original validator. | Answered. The two cited passages support the main benefits. |
| Who won the FIFA World Cup in 2022? | No candidate passed 0.40. | No generation call. | Rejected at retrieval. |
| What is the recipe for chocolate cake? | No candidate passed 0.40. | No generation call. | Rejected at retrieval. |

All six in-domain replay completions finished with `stop`. The four investigated failures had relevant evidence, a nonempty answer and an unrecognized citation spelling. No API error or token-limit finish occurred in the completed live runs. Filtering and MMR were held fixed.

The corrected validator maps known GPT-OSS source markers to document IDs in the current prompt and discards model-generated line locators. Its checks cover missing, malformed numeric and out-of-range references and truncated completions. A valid document number alone cannot establish that every claim follows from its excerpt.

The evaluation program saves candidate IDs, cosine scores, L2 distances, the selected context, the raw answer text, finish reason and final decision to a local trace. The results CSVs and metric summaries are suitable for Git. Imported source passages and full traces stay local. Latency includes query embedding, retrieval, validation and generation where applicable, after loading the index and encoder. The sample includes only two unrelated questions.
