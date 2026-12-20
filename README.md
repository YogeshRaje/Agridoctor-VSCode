# Agri Doctor

Agri Doctor is a Streamlit application that runs a two-agent crop-health
workflow. The Pathologist Agent uses a Groq vision model to assess an uploaded
plant image. Its diagnostic report is passed to the Extension Officer Agent,
which generates a farmer-friendly advisory using a Groq text model.
The interface has separate Crop Diagnosis, Chat Assistant, Performance
Dashboard, and OWASP / Red Team tabs.

The assessment is preliminary and is not a confirmed laboratory diagnosis.
The app avoids pesticide dosages and directs farmers to local agricultural
professionals for uncertain cases or locally approved treatment guidance.

## Run locally

1. Use Python 3.10 or later.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Configure credentials in the local `.env` file. The application reads them
   server-side; it does not ask users to enter or display API keys. Never commit
   API keys.

   Required for image diagnosis:
   - `GROQ_API_KEY`

   The same `GROQ_API_KEY` is used by both agents.

   Optional model settings:
   - `GROQ_VISION_MODEL_ID` (default: `qwen/qwen3.8-27b`)
   - `GROQ_TEXT_MODEL_ID` (default: `qwen/qwen3.8-27b`)

   The `.env` file is excluded from Git. Keep API keys only in that local file
   (or in the hosting platform's secret environment).

4. Start Streamlit:

   ```powershell
   streamlit run app.py
   ```

The application accepts JPG, JPEG, and PNG images up to 10 MB. Before upload,
image metadata is stripped. The image and farmer-supplied crop and region
labels are sent to Groq only after the user consents. The API key is never
included in reports or UI fields.

The chat assistant uses the Groq text model configured in `.env`, requires
separate consent, validates prompts and responses, limits history and tokens,
and does not have tools or external-action permissions.

## Guardrails

- Crop and region fields allow names only; prompt-injection text, links, code,
  profanity, and common PII formats are rejected.
- Image size and format are checked, EXIF/embedded metadata is removed, and
  image data is not written to disk.
- Only the fixed Groq API is called; redirects are disabled, API calls
  have timeouts, outputs are token-limited, and each app session is limited to
  five diagnosis attempts per minute.
- Agent outputs are schema-checked and normalized. Invalid or unusable image
  assessments fail closed; prompt-like text, PII/secrets, profanity, unsafe
  advice, and pesticide quantities are rejected or replaced with conservative
  guidance. The advisory is constrained by the first agent's report.
- The app has no agent-callable tools, database, SQL execution, or arbitrary
  network destination. It cannot apply treatments, send messages, or perform
  financial actions. A human-review checkbox is required before downloading
  a report.
- Model output is not independently fact-checked. Verify treatment and local
  regulatory guidance with an agricultural extension officer or plant expert.
- The OWASP / Red Team tab runs local deterministic probes for prompt injection,
  sensitive-information handling, output validation, excessive agency, system
  prompt disclosure, and bounded input/usage. These checks make no provider
  calls and are not a penetration test or an OWASP certification.

## Evaluation dashboard

The dashboard reports per-session workflow completion, successful agent
handoffs, agent success and error rates, per-agent latency, and guardrail
interventions, and combined agent-call latency. A metric coverage table
identifies clinical quality and safety scores that need labeled evaluation
data, RAG/tool metrics that do not apply, and token, throughput, and cost
metrics that are unavailable without usage and pricing telemetry.
