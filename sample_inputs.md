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
Invoke-RestMethod -Method Post -Uri "https://co-aa894e4e900e484d929099ab2f76db14.ecs.us-east-1.on.aws/predict" -ContentType "application/json" -Body $body
```

curl:

```bash
curl -s -X POST "https://co-aa894e4e900e484d929099ab2f76db14.ecs.us-east-1.on.aws/predict" -H "Content-Type: application/json" \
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

Service: https://co-aa894e4e900e484d929099ab2f76db14.ecs.us-east-1.on.aws

Model answering: `complaintiq-model` version 3 (alias `champion`, dataset v1). The predictions below were returned by the live service for the seven invented complaints above; they are model outputs, not ground truth.

| # | Topic | Product (confidence) | Issue group (confidence) | Top 3 Issue groups |
|---|---|---|---|---|
| 1 | Credit card fee | Credit card or prepaid card (95.5%) | Fees or interest (99.1%) | Fees or interest; Incorrect information on your report; Problem when making payments |
| 2 | Credit report error | Credit reporting, credit repair services, or other personal consumer reports (95.9%) | Incorrect information on your report (71.0%) | Incorrect information on your report; Problem with a credit reporting company's investigation into an existing problem; Improper use of your report |
| 3 | Debt collection | Debt collection (99.8%) | Other (50.1%) | Other; Communication tactics; Attempts to collect debt not owed |
| 4 | Mortgage payments | Mortgage (95.7%) | Trouble during payment process (96.3%) | Trouble during payment process; Problem with a credit reporting company's investigation into an existing problem; Incorrect information on your report |
| 5 | Bank account closed | Checking or savings account (97.1%) | Closing an account (84.3%) | Closing an account; Managing an account; Other |
| 6 | Student loan servicer | Student loan (91.4%) | Dealing with your lender or servicer (95.6%) | Dealing with your lender or servicer; Incorrect information on your report; Struggling to pay your loan |
| 7 | Money transfer | Money transfer, virtual currency, or money service (79.9%) | Other (63.1%) | Other; Fraud or scam; Charged fees or interest you didn't expect |
