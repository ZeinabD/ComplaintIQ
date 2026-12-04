# Sample inputs

These complaints are **invented** for demonstration (no real consumer text). Paste any of them
into the web page, or send them to the API. The service must be ready first (`GET /ready` returns 200,
which takes about 40 seconds after the container starts), and `GET /model-info` shows which model
version answers.

| # | Topic | Complaint text |
|---|---|---|
| 1 | Credit card fee | I was charged a late fee on my credit card even though I paid the full balance three days before the due date. I called customer service twice and each time I was told the fee would be removed, but it still appears on my statement. I want the fee refunded. |
| 2 | Credit report error | There is an account on my credit report that I never opened. I sent a letter to the credit bureau a month ago asking them to investigate and remove it, but they replied that the information is accurate without explaining what they checked. This is hurting my credit score. |
| 3 | Debt collection | A collection agency keeps calling me about a debt that I do not recognize. They call early in the morning and have also contacted my employer. I asked them in writing to send proof of the debt and they have not done so. |
| 4 | Mortgage payments | My mortgage servicer applied my last two payments late and charged me late fees, although I made both payments on time through their online portal. When I asked for a payment history they sent a document that does not match my bank records. |
| 5 | Bank account closed | The bank closed my checking account without warning and held the remaining balance for several weeks. When I asked why, the representative said they could not share the reason. I still do not have access to my money. |
| 6 | Student loan servicer | After I switched to a new loan servicer, my student loan payments were not credited to my account for two months and my balance went up. The new servicer says they cannot see the payments made to the previous servicer. |
| 7 | Money transfer | I sent money to my sister through a transfer app and the payment was marked as completed, but she never received it. The company has not answered my messages for two weeks and will not tell me where the money went. |

## Try it from a terminal

PowerShell:

```powershell
$body = @{ text = "I was charged a late fee on my credit card even though I paid on time." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "<SERVICE-URL>/predict" -ContentType "application/json" -Body $body
```

curl:

```bash
curl -s -X POST "<SERVICE-URL>/predict" -H "Content-Type: application/json" \
  -d '{"text": "I was charged a late fee on my credit card even though I paid on time."}'
```

The response contains `product`, `product_confidence`, `issue_group`, `issue_group_confidence` and
`issue_top3` (the three most likely Issue groups).

## Inputs the API rejects (HTTP 422)

| Input | Why |
|---|---|
| `{"text": ""}` or only spaces | The complaint is empty |
| a text of more than 10,000 characters | Out of range |
| `{}` or `{"wrong": "field"}` | The `text` field is missing |
| `{"text": null}` or `{"text": ["a", "b"]}` | The `text` field has the wrong type |

When the model is not loaded yet, `POST /predict` returns 503 and `GET /ready` returns 503.

## Results on the production service

_To be filled in after the production deployment: model version, and the product and issue group
returned for each sample._