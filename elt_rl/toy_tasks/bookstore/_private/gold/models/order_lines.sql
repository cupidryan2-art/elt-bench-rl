select
    o.order_id,
    o.customer_id,
    o.book_id,
    b.title,
    b.genre,
    cast(o.order_date as date) as order_date,
    o.quantity,
    round(o.quantity * b.price * (1 - coalesce(o.discount, 0)), 2) as revenue,
    coalesce(o.discount, 0) > 0 as is_discounted
from raw.orders o
join raw.books b on o.book_id = b.book_id
