# Run in a container

```bash
docker build -t callctl .
docker run --rm -v "$PWD:/work" --env-file .env callctl agents validate front-desk
docker run --rm -p 7860:7860 -v "$PWD:/work" --env-file .env \
  callctl agents serve front-desk --host 0.0.0.0 --public-url https://voice.example.com
```

The image runs as a non-root user; agents, campaigns and the call database live in the mounted folder. CI builds and runs the image on every push.
