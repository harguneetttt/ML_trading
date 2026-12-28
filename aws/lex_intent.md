# Lex V2 setup
- Intent name: GetSignals
- Sample utterances: "show me today's signals", "what are the top stocks", "give me the research picks"
- Fulfilment: enable the Lambda code hook and attach lambda_function.lambda_handler
- Lambda env vars: BUCKET, KEY (default signals.json)
- IAM: allow only s3:GetObject on that one object, plus CloudWatch Logs
