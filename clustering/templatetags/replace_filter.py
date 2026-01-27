from django import template

register = template.Library()

@register.filter(name='replace')
def replace(value, args):
    """
    Replace string di template
    Usage: {{ text|replace:"old,new" }}
    """
    try:
        old, new = args.split(',', 1)  # Split hanya 1x di koma pertama
        return str(value).replace(old, new)
    except:
        return value