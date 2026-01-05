import csv
import re

with open('Legenda-zabrosennoj-taverny.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Разделим весь текст на стихотворения
entries = re.split(r'=+ (\d+)\. (.*?) =+=', text)[1:]  # Пропускаем первый элемент до первого заголовка

# Результат будет [(номер, название, стих), ...]
poems = []
for i in range(0, len(entries), 3):
    number = entries[i].strip()
    title = entries[i + 1].strip()
    body = entries[i + 2]

    # Убираем комментарии
    body = re.sub(r'Комментарий к \d+.*?(?=(\n={5,}|$))', '', body, flags=re.DOTALL)

    # Убираем лишние пробелы и переносы строк, превращаем стих в одну строку
    body = ' '.join(line.strip() for line in body.splitlines() if line.strip())
    poems.append((number, title, body))

# Сохраняем в CSV
with open('poems.csv', 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Номер', 'Название', 'Стих'])  # заголовки
    writer.writerows(poems)
