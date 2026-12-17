; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat>, <128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vadd.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

define void @__pypto_vf__preplanned_vector__2_1(ptr addrspace(6) %0, i64 %1, i64 %2, i64 %3) #0 {
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 49152
  %6 = getelementptr i16, ptr addrspace(6) %0, i64 50176
  %7 = getelementptr i16, ptr addrspace(6) %0, i64 32768
  br label %8

8:                                                ; preds = %aivscope.latch, %4
  %9 = phi i64 [ %126, %aivscope.latch ], [ 0, %4 ]
  %10 = icmp slt i64 %9, 1
  br i1 %10, label %11, label %127

11:                                               ; preds = %8
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %13 = mul i64 %1, 32
  %14 = call <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat 0xR0000, <256 x i1> %12, i32 1)
  br label %15

15:                                               ; preds = %23, %11
  %16 = phi i16 [ %53, %23 ], [ 0, %11 ]
  %17 = phi <128 x bfloat> [ %49, %23 ], [ %14, %11 ]
  %18 = phi <128 x bfloat> [ %50, %23 ], [ %14, %11 ]
  %19 = phi <128 x bfloat> [ %51, %23 ], [ %14, %11 ]
  %20 = phi <128 x bfloat> [ %52, %23 ], [ %14, %11 ]
  %21 = phi ptr addrspace(6) [ %44, %23 ], [ %5, %11 ]
  %22 = icmp slt i16 %16, 32
  br i1 %22, label %23, label %54

23:                                               ; preds = %15
  %24 = sext i16 %16 to i64
  %25 = add i64 %13, %24
  %26 = mul i64 %25, 512
  %27 = add i64 %26, 128
  %28 = add i64 %26, 256
  %29 = add i64 %26, 384
  %30 = mul i64 %26, 2
  %31 = getelementptr i8, ptr addrspace(6) %0, i64 %30
  %32 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %31, i32 0, i32 0, i32 0)
  %33 = mul i64 %27, 2
  %34 = getelementptr i8, ptr addrspace(6) %0, i64 %33
  %35 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %34, i32 0, i32 0, i32 0)
  %36 = mul i64 %28, 2
  %37 = getelementptr i8, ptr addrspace(6) %0, i64 %36
  %38 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %37, i32 0, i32 0, i32 0)
  %39 = mul i64 %29, 2
  %40 = getelementptr i8, ptr addrspace(6) %0, i64 %39
  %41 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %40, i32 0, i32 0, i32 0)
  %42 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %21, i32 2, i32 2, i32 1)
  %43 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %42, 0
  %44 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %42, 1
  %45 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %32, <128 x bfloat> %14, <256 x i1> %12)
  %46 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %35, <128 x bfloat> %14, <256 x i1> %12)
  %47 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %38, <128 x bfloat> %14, <256 x i1> %12)
  %48 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %41, <128 x bfloat> %14, <256 x i1> %12)
  %49 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %17, <128 x bfloat> %45, <128 x bfloat> %43, <256 x i1> %12)
  %50 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %18, <128 x bfloat> %46, <128 x bfloat> %43, <256 x i1> %12)
  %51 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %19, <128 x bfloat> %47, <128 x bfloat> %43, <256 x i1> %12)
  %52 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %20, <128 x bfloat> %48, <128 x bfloat> %43, <256 x i1> %12)
  %53 = add i16 %16, 1
  br label %15

54:                                               ; preds = %15
  %55 = call <128 x bfloat> @llvm.hivm.vadd.s.x.v128bf16(<128 x bfloat> %17, <128 x bfloat> %14, <256 x i1> %12)
  %56 = mul i64 %2, 512
  %57 = trunc i64 %56 to i16
  %58 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %57, i32 0)
  %59 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -32768, <256 x i1> %12, i32 1)
  %60 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 7, <256 x i1> %12, i32 1)
  %61 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 127, <256 x i1> %12, i32 1)
  %62 = mul i64 %3, 512
  %63 = bitcast <128 x bfloat> %55 to <128 x i16>
  %64 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %58, i16 3, <256 x i1> %12)
  %65 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %63, i16 15, <256 x i1> %12)
  %66 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %58, <128 x i16> %60, <256 x i1> %12)
  %67 = bitcast <128 x i16> %64 to <64 x i32>
  %68 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %6, <64 x i32> %67, <256 x i1> %12)
  %69 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %65, <128 x i16> %59, <256 x i1> %12)
  %70 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16> %66, <128 x i16> %68, <256 x i1> %12)
  %71 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %63, <128 x i16> %69, <256 x i1> %12)
  %72 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %71, <128 x i16> %61, <256 x i1> %70)
  call void @llvm.hivm.mem.bar.vld.vst()
  %73 = call <128 x bfloat> @llvm.hivm.vadd.s.x.v128bf16(<128 x bfloat> %18, <128 x bfloat> %14, <256 x i1> %12)
  %74 = add i64 %56, 128
  %75 = trunc i64 %74 to i16
  %76 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %75, i32 0)
  %77 = mul i64 %62, 2
  %78 = getelementptr i8, ptr addrspace(6) %7, i64 %77
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %72, ptr addrspace(6) %78, i32 0, i32 1, i32 0, <256 x i1> %12)
  %79 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %76, i16 3, <256 x i1> %12)
  call void @llvm.hivm.mem.bar.vst.vld()
  %80 = bitcast <128 x bfloat> %73 to <128 x i16>
  %81 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %80, i16 15, <256 x i1> %12)
  %82 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %76, <128 x i16> %60, <256 x i1> %12)
  %83 = call <128 x bfloat> @llvm.hivm.vadd.s.x.v128bf16(<128 x bfloat> %19, <128 x bfloat> %14, <256 x i1> %12)
  %84 = add i64 %56, 256
  %85 = trunc i64 %84 to i16
  %86 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %85, i32 0)
  %87 = add i64 %62, 128
  %88 = bitcast <128 x i16> %79 to <64 x i32>
  %89 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %6, <64 x i32> %88, <256 x i1> %12)
  %90 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %81, <128 x i16> %59, <256 x i1> %12)
  %91 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %86, i16 3, <256 x i1> %12)
  %92 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16> %82, <128 x i16> %89, <256 x i1> %12)
  %93 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %80, <128 x i16> %90, <256 x i1> %12)
  %94 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %93, <128 x i16> %61, <256 x i1> %92)
  %95 = mul i64 %87, 2
  %96 = getelementptr i8, ptr addrspace(6) %7, i64 %95
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %94, ptr addrspace(6) %96, i32 0, i32 1, i32 0, <256 x i1> %12)
  call void @llvm.hivm.mem.bar.vst.vld()
  %97 = bitcast <128 x bfloat> %83 to <128 x i16>
  %98 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %97, i16 15, <256 x i1> %12)
  %99 = bitcast <128 x i16> %91 to <64 x i32>
  %100 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %6, <64 x i32> %99, <256 x i1> %12)
  %101 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %86, <128 x i16> %60, <256 x i1> %12)
  %102 = call <128 x bfloat> @llvm.hivm.vadd.s.x.v128bf16(<128 x bfloat> %20, <128 x bfloat> %14, <256 x i1> %12)
  %103 = add i64 %56, 384
  %104 = trunc i64 %103 to i16
  %105 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %104, i32 0)
  %106 = add i64 %62, 256
  %107 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %98, <128 x i16> %59, <256 x i1> %12)
  %108 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16> %101, <128 x i16> %100, <256 x i1> %12)
  %109 = call <128 x i16> @llvm.hivm.vshrs.u.x.v128i16(<128 x i16> %105, i16 3, <256 x i1> %12)
  %110 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %97, <128 x i16> %107, <256 x i1> %12)
  %111 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %110, <128 x i16> %61, <256 x i1> %108)
  %112 = mul i64 %106, 2
  %113 = getelementptr i8, ptr addrspace(6) %7, i64 %112
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %111, ptr addrspace(6) %113, i32 0, i32 1, i32 0, <256 x i1> %12)
  call void @llvm.hivm.mem.bar.vst.vld()
  %114 = bitcast <128 x bfloat> %102 to <128 x i16>
  %115 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %114, i16 15, <256 x i1> %12)
  %116 = call <128 x i16> @llvm.hivm.vand.x.v128i16(<128 x i16> %105, <128 x i16> %60, <256 x i1> %12)
  %117 = bitcast <128 x i16> %109 to <64 x i32>
  %118 = call <128 x i16> @llvm.hivm.vgather2.v300.v128u16(ptr addrspace(6) %6, <64 x i32> %117, <256 x i1> %12)
  %119 = add i64 %62, 384
  %120 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %115, <128 x i16> %59, <256 x i1> %12)
  %121 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16> %116, <128 x i16> %118, <256 x i1> %12)
  %122 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %114, <128 x i16> %120, <256 x i1> %12)
  %123 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %122, <128 x i16> %61, <256 x i1> %121)
  %124 = mul i64 %119, 2
  %125 = getelementptr i8, ptr addrspace(6) %7, i64 %124
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %123, ptr addrspace(6) %125, i32 0, i32 1, i32 0, <256 x i1> %12)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %54
  %126 = add i64 %9, 1
  br label %8, !llvm.loop !1

127:                                              ; preds = %8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
