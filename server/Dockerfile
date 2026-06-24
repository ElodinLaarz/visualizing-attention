FROM golang:1.23 AS build
WORKDIR /src
COPY go.mod ./
RUN go mod download || true
COPY . .
RUN CGO_ENABLED=0 go build -o /bin/server .

FROM gcr.io/distroless/static-debian12
WORKDIR /app
COPY --from=build /bin/server /app/server
COPY web /app/web
EXPOSE 8080
ENV INFER_URL=http://infer:8000
CMD ["/app/server"]
