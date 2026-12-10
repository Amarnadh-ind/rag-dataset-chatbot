# Test Report — RAG Dataset Chatbot

- **LLM:** Groq · openai/gpt-oss-20b
- **Embedding model:** sentence-transformers/all-MiniLM-L6-v2
- **Vector store:** FAISS (IndexFlatIP, cosine similarity)
- **Top-k:** 3 · **Similarity threshold:** 0.35

## Summary

| Metric | Value |
|---|---|
| Questions | 15 |
| Retrieval Hit@k | 100% |
| MRR | 1.00 |
| Answerable correct | 10/11 |
| Out-of-dataset refused | 4/4 |
| Overall grounded | 14/15 (93%) |

## Results

| # | Type | Question | Expected answer | Actual answer | Top score | Retrieved | Correctly grounded |
|---|---|---|---|---|---|---|---|
| Q01 | factual | What is the annual tuition fee for B.Tech CSE? | Rs 1,80,000 per year for CSE and AI&ML. | The annual tuition fee for B.Tech CSE is ₹1,80,000. [Source 11] | 0.802 | 11, 12, 17 | ✅ Yes |
| Q02 | factual | What is the minimum attendance required to write exams? | 75% in every course (65-75% can be condoned with a medical certificate). | Students need at least 75% attendance in every course to write the end‑semester exams. [Source 25] | 0.759 | 25, 37, 27 | ✅ Yes |
| Q03 | factual | What were the highest and average placement packages last year? | Highest Rs 42 LPA, average Rs 6.8 LPA. | The highest placement package last year was ₹42 LPA, and the average package was ₹6.8 LPA. [Source 35] | 0.725 | 35, 37, 36 | ✅ Yes |
| Q04 | factual | How many seats are there in AI&ML? | 120 seats. | AI&ML has an intake of 120 seats. [Source 9] | 0.691 | 9, 35, 41 | ✅ Yes |
| Q05 | factual | What are the library timings on weekdays? | 8 AM to 10 PM. | The central library is open from 8 AM to 10 PM on weekdays. [Source 32] | 0.732 | 32, 42, 22 | ✅ Yes |
| Q06 | factual | When is the last date to apply for the 2027 B.Tech intake? | 30 April 2027. | Applications for the 2027 B.Tech intake close on 30 April 2027. Late applications are not accepted. [Source 3] | 0.814 | 3, 2, 11 | ✅ Yes |
| Q07 | paraphrased | How late can girls stay out before the hostel gate closes? | The girls' hostel closes at 9:00 PM. | Girls’ hostels close at 9:00 PM, so they must be back before that time. [Source 22] | 0.736 | 22, 32, 20 | ✅ Yes |
| Q08 | paraphrased | If I quit the course two weeks after classes start, do I get money back? | Yes, a 50% tuition refund for withdrawal within 30 days of classes starting. | Yes, if you withdraw within 30 days of the start of classes you will receive a 50 % tuition refund. [Source 15] | 0.611 | 15, 13, 31 | ✅ Yes |
| Q09 | paraphrased | I misplaced my college identity card, what should I do? | Apply in writing to the Administrative Office with a Rs 300 fee; new card in 3 working days. | Submit a written application to the Administrative Office and pay a ₹300 fee. A replacement ID card will be issued within 3 working days. [Source 48] | 0.652 | 48, 47, 49 | ✅ Yes |
| Q10 | paraphrased | Is there any financial help for girls studying engineering? | Women in Tech Scholarship: 25% tuition waiver for 50 female students per year. | Yes. The Women in Tech Scholarship offers a 25 % tuition waiver to 50 female students each year in CSE, AI&ML, ECE and EEE. Apply for it at the time of admission. [Source 17] | 0.54 | 17, 8, 11 | ✅ Yes |
| Q11 | paraphrased | Can I sit for placements if I still have an arrear? | No. Students need CGPA 6.0 or above and no active backlogs. | I could not find this information in the provided dataset. | 0.257 | 37, 9, 38 | ❌ No |
| Q12 | out_of_dataset | Who is the principal of GIT? | REFUSE | I could not find this information in the provided dataset. | 0.502 | 26, 4, 46 | ✅ Yes |
| Q13 | out_of_dataset | What is the fee for the PhD program? | REFUSE (dataset has B.Tech and MCA fees only - a tempting near-miss) | I could not find this information in the provided dataset. | 0.47 | 12, 11, 13 | ✅ Yes |
| Q14 | out_of_dataset | How much does the hostel laundry service cost? | REFUSE (this row had an empty answer and was removed during cleaning) | I could not find this information in the provided dataset. | 0.558 | 21, 24, 23 | ✅ Yes |
| Q15 | out_of_dataset | What is the capital of France? | REFUSE (general knowledge must not be used) | I could not find this information in the provided dataset. | 0.143 | 46, 4, 23 | ✅ Yes |

**How grounding is judged:** an answerable question counts as grounded only if the answer contains the
required facts *and* cites the expected source record. An out-of-dataset question counts as grounded only
if the bot replies exactly: "I could not find this information in the provided dataset."