class globalval_mangement(object):
	instance=None
	init_flag=False
	def __new__(cls,*args,**kwargs):
		if cls.instance is None:
			cls.instance=super().__new__(cls)
	def _init():
		if globalval_mangement.init_flag:
			return
		global _global_dict
		_global_dict={}
		globalval_mangement.init_flag=True

	def set_value(key,value):
		_global_dict[key]=value 

	def get_value(key,defValue=False):
		try:
			return _global_dict[key]
		except KeyError:
			return defValue