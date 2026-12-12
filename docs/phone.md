# Phone calls

Bring your own Twilio account. callctl never changes your number's settings.

```bash
uv run callctl agents call front-desk --to +13135550100       # place one call, print transcript cost
uv run callctl agents serve front-desk --tunnel                # answer calls; prints the webhook URL to set
```

- `--tunnel` opens a free Cloudflare quick tunnel (no account), or ngrok. Quick tunnels are rate limited, so for many calls keep one open and pass `--public-url`.
- Browser calls are off on a public URL: they have no login, so anyone who found it could talk to the agent, run its tools and spend on its models. `--browser` turns them on anyway. Locally (`agents talk`) they answer only requests addressed to localhost, so a tunnel or proxy pointed at that port gets nothing.
- `/twilio/voice` checks Twilio's request signature, and each media stream needs a one-time token minted for that call.
- The caller's number (caller ID) goes to the agent and to every tool call, so agents never ask for it.
- `transfer_call` hands the live call to a person through Twilio.
- Needs `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, and `TWILIO_PHONE_NUMBER` for outbound.
