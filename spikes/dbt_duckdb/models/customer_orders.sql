-- model A: one row per customer, completed orders only
select
    c.customer_id,
    c.customer_name,
    c.region,
    count(o.order_id) as order_count,
    coalesce(sum(o.amount), 0) as total_amount
from {{ ref('raw_customers') }} as c
left join {{ ref('raw_orders') }} as o
    on o.customer_id = c.customer_id
    and o.status = 'completed'
group by 1, 2, 3
