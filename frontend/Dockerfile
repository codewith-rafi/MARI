# The interface as a static site. /api is forwarded to the Python API, so the browser sees one address.
#   docker build -t mari-interface frontend
#   docker run --rm -p 127.0.0.1:8080:80 mari-interface
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:1.29-alpine
# Where the API runs. The default is a program started on the same computer, outside Docker.
ENV API_UPSTREAM=http://host.docker.internal:8000
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
