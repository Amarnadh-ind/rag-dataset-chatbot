# Dataset: Greenfield Institute of Technology (GIT) FAQ

`college_faq.csv` is a **synthetic** college FAQ dataset created for this assignment. GIT is a fictional
institute; all names, fees, dates and contacts are made up so the chatbot can be tested against known answers.

| Column | Meaning |
|---|---|
| `id` | Record id, shown as the source citation in the chatbot |
| `category` | Admissions, Programs, Fees, Scholarships, Hostel, Academics, Library, Placements, Campus Facilities, Contact, Student Services |
| `question` | FAQ question |
| `answer` | FAQ answer |

The file has **53 raw rows**. Three are deliberately bad so the cleaning step has real work to do:

- **Row 51**: near-duplicate of row 3 (different case and extra spaces), removed as a near-duplicate.
- **Row 52**: question with an empty answer (hostel laundry fee), removed as a missing record.
  Test question Q14 asks about it, and the bot must refuse.
- **Row 53**: exact duplicate of row 25, removed as an exact duplicate.

After cleaning, **50 records** are indexed.
