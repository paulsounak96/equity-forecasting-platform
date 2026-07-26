FROM golang:1.22-alpine
WORKDIR /app
COPY . .
RUN go build -o scraper ./cmd
CMD ["/app/scraper"]
