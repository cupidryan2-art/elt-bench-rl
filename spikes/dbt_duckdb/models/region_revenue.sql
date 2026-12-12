-- model B: built on model A
select
    region,
    count(*) as customer_count,
    sum(order_count) as order_count,
    sum(total_amount) as total_amount
from {{ ref('customer_orders') }}
group by 1
