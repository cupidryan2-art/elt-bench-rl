select
    c.customer_id,
    c.name,
    c.is_member,
    count(ol.order_id) as num_orders,
    coalesce(round(sum(ol.revenue), 2), 0) as total_spent,
    max(ol.order_date) as last_order_date
from raw.customers c
left join {{ ref('order_lines') }} ol on ol.customer_id = c.customer_id
group by c.customer_id, c.name, c.is_member
