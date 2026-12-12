select
    genre,
    count(*) as num_orders,
    sum(quantity) as total_quantity,
    round(sum(revenue), 2) as total_revenue,
    round(avg(revenue), 4) as avg_revenue_per_order,
    max(quantity) >= 5 as has_bulk_order
from {{ ref('order_lines') }}
group by genre
