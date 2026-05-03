from flask import Flask, render_template, request
from sentiment_analysis import analyze_product

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        product_id = request.form['product_id']
        overall_rating, recommendation, graph_filename = analyze_product(product_id)

        if overall_rating is None:
            return render_template('index.html', error="Product ID not found or has no reviews.")

        return render_template('result.html',
                               product_id=product_id,
                               overall_rating=overall_rating,
                               recommendation=recommendation,
                               graph_path=graph_filename)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
