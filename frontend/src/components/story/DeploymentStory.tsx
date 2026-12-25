export function DeploymentStory() {
  return (
    <div className="story-content">
      <h2>Deployment Pipeline</h2>

      <section>
        <h3>1. Containerization</h3>
        <p>
          The API runs in one small Docker image. It holds the FastAPI app and
          the model files, and nothing else: the frontend is built and hosted
          separately.
        </p>
        <div className="code-block">
          <code>
            FROM python:3.12-slim (pinned by digest)
            <br />
            pip install --require-hashes -r requirements.txt
            <br />
            COPY backend/ artifacts/
            <br />
            HEALTHCHECK: GET /api/v1/health
          </code>
        </div>
        <p>
          The health check uses the readiness route, which answers only once the
          model has loaded, so Docker marks the container healthy only when it
          can price a house.
        </p>
      </section>

      <section>
        <h3>2. Hosting</h3>
        <p>
          The container runs on a homelab server, reachable at
          tunisian-api.jncrd.dev. The React frontend is hosted on Vercel, which
          forwards every <code>/api/v1</code> request to that API. The browser
          only ever talks to the frontend's own address, so the API needs no
          CORS rules for it.
        </p>
      </section>

      <section>
        <h3>3. Configuration</h3>
        <p>The API needs no secrets. Three optional environment variables:</p>
        <div className="code-block">
          <code>
            # Where the model files are (default: the artifacts folder in the image)
            <br />
            ARTIFACTS_PATH=/app/artifacts
            <br />
            <br />
            # Origins allowed to call the API directly (default: any)
            <br />
            CORS_ALLOW_ORIGINS=https://example.com
            <br />
            <br />
            # Port uvicorn listens on (default: 8000)
            <br />
            PORT=8000
          </code>
        </div>
      </section>

      <section>
        <h3>4. CI</h3>
        <p>
          GitHub Actions runs on every pull request into main: the backend tests, a check
          that the API imports with only its runtime packages installed, the
          frontend lint and build, and a Docker build that starts the image and
          waits for it to report healthy. Deploys are done by hand.
        </p>
      </section>
    </div>
  );
}
