"""Build tests/fixtures/CUAD_mini.zip: three short made-up contracts laid out
like the CUAD v1 archive (CUAD_v1.json in SQuAD format plus the PDFs).

The contracts are invented for testing; they are not CUAD data. Needs
pdflatex. Run from the repository root: python scripts/make_fixture.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

FILLER = (
    "The parties shall cooperate in good faith and keep each other informed of matters "
    "reasonably related to the performance of this Agreement. Each party shall bear its own "
    "costs unless this Agreement says otherwise. Headings are for convenience only and do not "
    "affect interpretation. "
)

# Each contract: title, pages (list of paragraphs per page), labels {category: [span]}.
CONTRACTS = [
    {
        "title": "ACMEWIDGETS_01_02_2020-EX-10.1-SUPPLY AGREEMENT",
        "type": "Supply",
        "pages": [
            [
                "SUPPLY AGREEMENT",
                "This Supply Agreement is made between Acme Widgets, Inc. (Supplier) and Brightline Tools LLC (Buyer).",
                "1. Term. The initial term of this Agreement shall be three (3) years from the Effective Date.",
                FILLER * 3,
            ],
            [
                "2. Renewal. This Agreement shall automatically renew for successive one-year periods unless either party gives notice of non-renewal at least ninety (90) days before the end of the then-current term.",
                FILLER * 3,
                "3. Exclusivity. During the term, Buyer shall purchase widgets exclusively from Supplier and from no other source.",
            ],
            [
                "4. Assignment. Neither party may assign this Agreement without the prior written consent of the other party, which shall not be unreasonably withheld.",
                FILLER * 2,
                "5. Governing Law. This Agreement shall be governed by the laws of the State of Delaware, without regard to its conflict of laws principles.",
            ],
        ],
        "labels": {
            "Expiration Date": ["The initial term of this Agreement shall be three (3) years from the Effective Date."],
            "Renewal Term": ["This Agreement shall automatically renew for successive one-year periods"],
            "Notice Period To Terminate Renewal": ["unless either party gives notice of non-renewal at least ninety (90) days before the end of the then-current term."],
            "Exclusivity": ["Buyer shall purchase widgets exclusively from Supplier and from no other source."],
            "Anti-Assignment": ["Neither party may assign this Agreement without the prior written consent of the other party, which shall not be unreasonably withheld."],
            "Governing Law": ["This Agreement shall be governed by the laws of the State of Delaware, without regard to its conflict of laws principles."],
        },
    },
    {
        "title": "NORTHWINDSOFT_05_06_2019-EX-10.4-LICENSE AGREEMENT",
        "type": "License_Agreements",
        "pages": [
            [
                "SOFTWARE LICENSE AGREEMENT",
                "Northwind Software Corp. (Licensor) grants Harbor Analytics Ltd. (Licensee) a non-transferable license to the Software.",
                FILLER * 4,
            ],
            [
                "6. Limitation of Liability. In no event shall either party's aggregate liability under this Agreement exceed the fees paid by Licensee in the twelve (12) months preceding the claim.",
                FILLER * 2,
                # This span runs across the page break on purpose.
                "7. Audit. Licensor may, upon thirty (30) days' written notice and no more than once per year,",
            ],
            [
                "audit Licensee's records relating to its use of the Software.",
                "8. Termination for Convenience. Licensee may terminate this Agreement at any time, for any reason or no reason, upon sixty (60) days' written notice to Licensor.",
                FILLER * 3,
            ],
        ],
        "labels": {
            "Cap On Liability": ["In no event shall either party's aggregate liability under this Agreement exceed the fees paid by Licensee in the twelve (12) months preceding the claim."],
            "Audit Rights": ["Licensor may, upon thirty (30) days' written notice and no more than once per year, audit Licensee's records relating to its use of the Software."],
            "Termination For Convenience": ["Licensee may terminate this Agreement at any time, for any reason or no reason, upon sixty (60) days' written notice to Licensor."],
        },
    },
    {
        "title": "COASTALFREIGHT_11_12_2018-EX-10.2-SERVICES AGREEMENT",
        "type": "Service",
        "pages": [
            [
                "MASTER SERVICES AGREEMENT",
                "Coastal Freight Co. (Provider) shall provide logistics services to Meridian Retail Group (Customer).",
                "9. Insurance. Provider shall maintain commercial general liability insurance with limits of not less than \\$2,000,000 per occurrence.",
                FILLER * 3,
            ],
            [
                "10. Non-Competition. During the term and for one (1) year after, Provider shall not provide logistics services to any competitor of Customer in the State of California.",
                FILLER * 3,
                "11. Change of Control. Customer may terminate this Agreement if Provider undergoes a change of control.",
            ],
        ],
        "labels": {
            "Insurance": ["Provider shall maintain commercial general liability insurance with limits of not less than $2,000,000 per occurrence."],
            "Non-Compete": ["During the term and for one (1) year after, Provider shall not provide logistics services to any competitor of Customer in the State of California."],
            "Change Of Control": ["Customer may terminate this Agreement if Provider undergoes a change of control."],
        },
    },
]

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\pagestyle{empty}
\begin{document}
"""


def plain(par: str) -> str:
    return par.replace("\\$", "$")


def build(out: Path) -> None:
    work = Path(tempfile.mkdtemp())
    data, files = [], {}
    for c in CONTRACTS:
        body = "\n\\newpage\n".join("\n\n".join(page) for page in c["pages"])
        tex = work / "contract.tex"
        tex.write_text(PREAMBLE + body + "\n\\end{document}\n")
        subprocess.run(["pdflatex", "-interaction=batchmode", "contract.tex"], cwd=work, check=True, capture_output=True)
        pdf_path = f"CUAD_v1/full_contract_pdf/Part_I/{c['type']}/{c['title']}.pdf"
        files[pdf_path] = (work / "contract.pdf").read_bytes()
        context = "\n\n".join(plain(p) for page in c["pages"] for p in page)
        qas = []
        for cat in ["Governing Law", "Expiration Date", "Renewal Term", "Notice Period To Terminate Renewal",
                    "Termination For Convenience", "Change Of Control", "Anti-Assignment", "Exclusivity",
                    "Non-Compete", "Cap On Liability", "Audit Rights", "Insurance", "Document Name"]:
            answers = []
            for span in c["labels"].get(cat, []):
                answers.append({"text": span, "answer_start": max(0, context.find(span[:20]))})
            qas.append({"id": f"{c['title']}__{cat}", "question": f'Highlight the parts (if any) of this contract related to "{cat}".',
                        "answers": answers, "is_impossible": not answers})
        data.append({"title": c["title"], "paragraphs": [{"context": context, "qas": qas}]})
    files["CUAD_v1/CUAD_v1.json"] = json.dumps({"version": "aok_v1.0", "data": data}).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, blob in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            z.writestr(info, blob)
    shutil.rmtree(work)


if __name__ == "__main__":
    build(Path("tests/fixtures/CUAD_mini.zip"))
    print("wrote tests/fixtures/CUAD_mini.zip")
