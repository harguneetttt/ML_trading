"""AWS Lex V2 fulfilment: reads approved signals from a versioned S3 object."""
import json
import os
from datetime import date

import boto3

MAX_AGE_DAYS = 5


def reply(event, text, state="Fulfilled"):
    intent = event["sessionState"]["intent"]
    intent["state"] = state
    return {
        "sessionState": {"dialogAction": {"type": "Close"}, "intent": intent},
        "messages": [{"contentType": "PlainText", "content": text}],
    }


def lambda_handler(event, context):
    try:
        obj = boto3.client("s3").get_object(
            Bucket=os.environ["BUCKET"], Key=os.environ.get("KEY", "signals.json"))
        signals = json.loads(obj["Body"].read())
        as_of = date.fromisoformat(signals[0]["as_of"])
        if (date.today() - as_of).days > MAX_AGE_DAYS:
            return reply(event, "Signals are out of date, so I can't share them.", "Failed")
        top = sorted(signals, key=lambda s: s["probability"], reverse=True)[:5]
        lines = ", ".join(f"{s['Ticker']} {s['probability']:.0%}" for s in top)
        return reply(event, f"Research signals as of {as_of}: {lines}. Not financial advice.")
    except Exception as error:  # fail closed
        print(f"error: {error}")
        return reply(event, "Signals are unavailable right now.", "Failed")
