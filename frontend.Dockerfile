FROM nginx:stable-alpine

# Copy static HTML files from repository root into nginx www folder
COPY search_interface.html /usr/share/nginx/html/index.html

# If you have other static assets, copy them (images/css/js)
# Example: COPY static/ /usr/share/nginx/html/static/

EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
