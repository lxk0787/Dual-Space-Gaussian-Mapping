"""Editable ODF 1.2 text document from the same logical PDF content blocks."""
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

NS={'office':'urn:oasis:names:tc:opendocument:xmlns:office:1.0',
    'text':'urn:oasis:names:tc:opendocument:xmlns:text:1.0',
    'table':'urn:oasis:names:tc:opendocument:xmlns:table:1.0',
    'style':'urn:oasis:names:tc:opendocument:xmlns:style:1.0',
    'fo':'urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0',
    'draw':'urn:oasis:names:tc:opendocument:xmlns:drawing:1.0',
    'svg':'urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0',
    'xlink':'http://www.w3.org/1999/xlink',
    'manifest':'urn:oasis:names:tc:opendocument:xmlns:manifest:1.0'}
for prefix,uri in NS.items():ET.register_namespace(prefix,uri)


def tag(value):
    prefix,name=value.split(':',1);return '{'+NS[prefix]+'}'+name


def node(parent,name,attrs=None,text=None):
    e=ET.SubElement(parent,tag(name),{tag(k):str(v) for k,v in (attrs or {}).items()})
    e.text=text;return e


def write_odt(path,blocks):
    root=ET.Element(tag('office:document-content'),{tag('office:version'):'1.2'})
    faces=node(root,'office:font-face-decls')
    node(faces,'style:font-face',{'style:name':'NotoSC','svg:font-family':'Noto Sans SC'})
    automatic=node(root,'office:automatic-styles')
    for name,size,bold in [('Body',10,False),('Title',24,True),('Heading1',17,True),('Heading2',12,True),('Cell',8,False)]:
        style=node(automatic,'style:style',{'style:name':name,'style:family':'paragraph'})
        node(style,'style:text-properties',{'style:font-name':'NotoSC','fo:font-size':str(size)+'pt','fo:font-weight':'bold' if bold else 'normal','style:font-name-asian':'NotoSC','style:font-size-asian':str(size)+'pt'})
        node(style,'style:paragraph-properties',{'fo:margin-bottom':'0.13cm','fo:line-height':'135%'})
    cellstyle=node(automatic,'style:style',{'style:name':'GridCell','style:family':'table-cell'})
    node(cellstyle,'style:table-cell-properties',{'fo:border':'0.3pt solid #aab9c6','fo:padding':'0.08cm'})
    body=node(node(root,'office:body'),'office:text');pictures=[];table_count=0
    def para(parent,text,style='Body'):
        p=node(parent,'text:p',{'text:style-name':style})
        for i,line in enumerate(str(text).split('\n')):
            if i:node(p,'text:line-break').tail=line
            else:p.text=line
        return p
    for block in blocks:
        kind=block['kind']
        if kind=='p':para(body,block['text'],'Title' if block.get('style')=='Title' else 'Body')
        elif kind=='heading':
            node(body,'text:h',{'text:outline-level':block['level'],'text:style-name':'Heading'+str(block['level'])},block['text'])
        elif kind=='table':
            table_count+=1
            table=node(body,'table:table',{'table:name':'Table'+str(table_count)})
            for _ in block['headers']:node(table,'table:table-column')
            header=node(table,'table:table-header-rows')
            for i,row in enumerate([block['headers']]+block['rows']):
                tr=node(header if i==0 else table,'table:table-row')
                for value in row:
                    cell=node(tr,'table:table-cell',{'office:value-type':'string','table:style-name':'GridCell'});para(cell,value,'Cell')
        elif kind=='image':
            source=Path(block['path']);name='Pictures/'+str(len(pictures)+1)+source.suffix.lower();pictures.append((name,source))
            p=node(body,'text:p')
            frame=node(p,'draw:frame',{'draw:name':'Figure'+str(len(pictures)),'text:anchor-type':'as-char','svg:width':str(block['width_cm'])+'cm','svg:height':str(block['height_cm'])+'cm'})
            node(frame,'draw:image',{'xlink:href':name,'xlink:type':'simple','xlink:show':'embed','xlink:actuate':'onLoad'})
    styles=ET.Element(tag('office:document-styles'),{tag('office:version'):'1.2'})
    auto=node(styles,'office:automatic-styles');layout=node(auto,'style:page-layout',{'style:name':'Page'})
    node(layout,'style:page-layout-properties',{'fo:page-width':'21cm','fo:page-height':'29.7cm','fo:margin':'1.8cm'})
    masters=node(styles,'office:master-styles');node(masters,'style:master-page',{'style:name':'Standard','style:page-layout-name':'Page'})
    manifest=ET.Element(tag('manifest:manifest'),{tag('manifest:version'):'1.2'})
    mimetype='application/vnd.oasis.opendocument.text'
    for filename,mime in [('/',mimetype),('content.xml','text/xml'),('styles.xml','text/xml')]+[(name,'image/png' if source.suffix.lower()=='.png' else 'image/jpeg') for name,source in pictures]:
        node(manifest,'manifest:file-entry',{'manifest:full-path':filename,'manifest:media-type':mime})
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('mimetype',mimetype,compress_type=zipfile.ZIP_STORED)
        for filename,tree in [('content.xml',root),('styles.xml',styles),('META-INF/manifest.xml',manifest)]:
            z.writestr(filename,ET.tostring(tree,encoding='utf-8',xml_declaration=True),compress_type=zipfile.ZIP_DEFLATED)
        for name,source in pictures:z.write(source,name,compress_type=zipfile.ZIP_DEFLATED)
    return dict(tables=table_count,pictures=len(pictures),blocks=len(blocks))
