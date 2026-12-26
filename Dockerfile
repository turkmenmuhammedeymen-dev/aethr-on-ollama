FROM node:20-alpine
ENV NODE_ENV=production
WORKDIR /app
COPY back4app/package*.json ./
RUN npm ci --omit=dev
COPY back4app/main.js ./main.js
EXPOSE 8080
CMD ["npm", "start"]
