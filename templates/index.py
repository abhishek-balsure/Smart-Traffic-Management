from bs4 import BeautifulSoup
import requests
import pandas as pd
import datetime

# Target URL
URL = 'https://books.toscrape.com/catalogue/category/books/science_22/index.html'

# Headers for the request
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
}

# HTTP request
try:
    response = requests.get(URL, headers=HEADERS, timeout=10)
    response.raise_for_status()
    print("Connection successful!")
except requests.exceptions.RequestException as e:
    print("Connection error:", e)
    exit()

# Parse content with BeautifulSoup
soup = BeautifulSoup(response.content, "html.parser")

# Find all product blocks
all_products = soup.find_all(attrs={'class': 'col-xs-6 col-sm-4 col-md-3 col-lg-3'})

# Rating mapping
rating_map = {'One': 1, 'Two': 2, 'Three': 3, 'Four': 4, 'Five': 5}

# Final product list
final_products = []

for product in all_products:
    name = product.h3.a['title'].split(':')[0]
    price = product.find(attrs={'class': 'price_color'}).text
    rating_class = product.find(attrs={'class': 'star-rating'})['class'][1]
    rating = rating_map.get(rating_class, 0)
    availability = product.find(attrs={'class': 'instock availability'}).text.strip()

    final_products.append({
        'name': name,
        'price': price,
        'rating': rating,
        'Instock_Availability': availability
    })

# Create DataFrame from the scraped list
df = pd.DataFrame(final_products, columns=["name", "price", "rating", "Instock_Availability"])

# Save to CSV
df.to_csv("all_books.csv", index=False)

print("\nDataFrame:")
print(df)
print("\nCSV saved as 'all_books.csv'")
