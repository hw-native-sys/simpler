; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat>, <128 x bfloat>, <128 x bfloat>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__score_short_vector_0(ptr addrspace(6) %0, i64 %1, i64 %2) #0 {
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 100352
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 98304
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %119, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %120

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = mul i64 %1, 64
  %12 = mul i64 %2, 32
  %13 = call <128 x bfloat> @llvm.hivm.vdups.z.v128bf16(bfloat 0xR0000, <256 x i1> %10, i32 1)
  %14 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -32768, <256 x i1> %10, i32 1)
  br label %15

15:                                               ; preds = %26, %9
  %16 = phi i16 [ %85, %26 ], [ 0, %9 ]
  %17 = phi <128 x bfloat> [ %70, %26 ], [ %13, %9 ]
  %18 = phi <128 x bfloat> [ %71, %26 ], [ %13, %9 ]
  %19 = phi <128 x bfloat> [ %75, %26 ], [ %13, %9 ]
  %20 = phi <128 x bfloat> [ %79, %26 ], [ %13, %9 ]
  %21 = phi <128 x bfloat> [ %81, %26 ], [ %13, %9 ]
  %22 = phi <128 x bfloat> [ %82, %26 ], [ %13, %9 ]
  %23 = phi <128 x bfloat> [ %83, %26 ], [ %13, %9 ]
  %24 = phi <128 x bfloat> [ %84, %26 ], [ %13, %9 ]
  %25 = icmp slt i16 %16, 32
  br i1 %25, label %26, label %86

26:                                               ; preds = %15
  %27 = sext i16 %16 to i64
  %28 = add i64 %11, %27
  %29 = mul i64 %28, 512
  %30 = add i64 %29, 16384
  %31 = add i64 %29, 128
  %32 = add i64 %29, 256
  %33 = add i64 %29, 384
  %34 = add i64 %29, 16512
  %35 = add i64 %29, 16640
  %36 = add i64 %29, 16768
  %37 = mul i64 %29, 2
  %38 = getelementptr i8, ptr addrspace(6) %0, i64 %37
  %39 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %38, i32 0, i32 0, i32 0)
  %40 = mul i64 %31, 2
  %41 = getelementptr i8, ptr addrspace(6) %0, i64 %40
  %42 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %41, i32 0, i32 0, i32 0)
  %43 = mul i64 %32, 2
  %44 = getelementptr i8, ptr addrspace(6) %0, i64 %43
  %45 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %44, i32 0, i32 0, i32 0)
  %46 = mul i64 %33, 2
  %47 = getelementptr i8, ptr addrspace(6) %0, i64 %46
  %48 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %47, i32 0, i32 0, i32 0)
  %49 = mul i64 %30, 2
  %50 = getelementptr i8, ptr addrspace(6) %0, i64 %49
  %51 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %50, i32 0, i32 0, i32 0)
  %52 = mul i64 %34, 2
  %53 = getelementptr i8, ptr addrspace(6) %0, i64 %52
  %54 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %53, i32 0, i32 0, i32 0)
  %55 = mul i64 %35, 2
  %56 = getelementptr i8, ptr addrspace(6) %0, i64 %55
  %57 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %56, i32 0, i32 0, i32 0)
  %58 = add i64 %12, %27
  %59 = add i64 %58, 32
  %60 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %39, <128 x bfloat> %13, <256 x i1> %10)
  %61 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %42, <128 x bfloat> %13, <256 x i1> %10)
  %62 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %45, <128 x bfloat> %13, <256 x i1> %10)
  %63 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %48, <128 x bfloat> %13, <256 x i1> %10)
  %64 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %51, <128 x bfloat> %13, <256 x i1> %10)
  %65 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %54, <128 x bfloat> %13, <256 x i1> %10)
  %66 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %57, <128 x bfloat> %13, <256 x i1> %10)
  %67 = mul i64 %58, 2
  %68 = getelementptr i8, ptr addrspace(6) %4, i64 %67
  %69 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %68, i32 0, i32 2, i32 0)
  %70 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %17, <128 x bfloat> %60, <128 x bfloat> %69, <256 x i1> %10)
  %71 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %18, <128 x bfloat> %61, <128 x bfloat> %69, <256 x i1> %10)
  %72 = mul i64 %36, 2
  %73 = getelementptr i8, ptr addrspace(6) %0, i64 %72
  %74 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %73, i32 0, i32 0, i32 0)
  %75 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %19, <128 x bfloat> %62, <128 x bfloat> %69, <256 x i1> %10)
  %76 = mul i64 %59, 2
  %77 = getelementptr i8, ptr addrspace(6) %4, i64 %76
  %78 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %77, i32 0, i32 2, i32 0)
  %79 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %20, <128 x bfloat> %63, <128 x bfloat> %69, <256 x i1> %10)
  %80 = call <128 x bfloat> @llvm.hivm.vmax.s.x.v128bf16(<128 x bfloat> %74, <128 x bfloat> %13, <256 x i1> %10)
  %81 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %21, <128 x bfloat> %64, <128 x bfloat> %78, <256 x i1> %10)
  %82 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %22, <128 x bfloat> %65, <128 x bfloat> %78, <256 x i1> %10)
  %83 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %23, <128 x bfloat> %66, <128 x bfloat> %78, <256 x i1> %10)
  %84 = call <128 x bfloat> @llvm.hivm.vmula.s.m.v128bf16(<128 x bfloat> %24, <128 x bfloat> %80, <128 x bfloat> %78, <256 x i1> %10)
  %85 = add i16 %16, 1
  br label %15

86:                                               ; preds = %15
  %87 = bitcast <128 x bfloat> %17 to <128 x i16>
  %88 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %87, i16 15, <256 x i1> %10)
  %89 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %88, <256 x i1> %10)
  %90 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %87, <128 x i16> %89, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vld.vst()
  %91 = bitcast <128 x bfloat> %18 to <128 x i16>
  %92 = bitcast <128 x bfloat> %19 to <128 x i16>
  %93 = bitcast <128 x bfloat> %20 to <128 x i16>
  %94 = bitcast <128 x bfloat> %21 to <128 x i16>
  %95 = bitcast <128 x bfloat> %22 to <128 x i16>
  %96 = bitcast <128 x bfloat> %23 to <128 x i16>
  %97 = bitcast <128 x bfloat> %24 to <128 x i16>
  %98 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %91, i16 15, <256 x i1> %10)
  %99 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %92, i16 15, <256 x i1> %10)
  %100 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %93, i16 15, <256 x i1> %10)
  %101 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %94, i16 15, <256 x i1> %10)
  %102 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %95, i16 15, <256 x i1> %10)
  %103 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %96, i16 15, <256 x i1> %10)
  %104 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %97, i16 15, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %90, ptr addrspace(6) %5, i32 0, i32 1, i32 0, <256 x i1> %10)
  %105 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %98, <256 x i1> %10)
  %106 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %99, <256 x i1> %10)
  %107 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %100, <256 x i1> %10)
  %108 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %101, <256 x i1> %10)
  %109 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %102, <256 x i1> %10)
  %110 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %103, <256 x i1> %10)
  %111 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %14, <128 x i16> %104, <256 x i1> %10)
  %112 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %91, <128 x i16> %105, <256 x i1> %10)
  %113 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %92, <128 x i16> %106, <256 x i1> %10)
  %114 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %93, <128 x i16> %107, <256 x i1> %10)
  %115 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %94, <128 x i16> %108, <256 x i1> %10)
  %116 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %95, <128 x i16> %109, <256 x i1> %10)
  %117 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %96, <128 x i16> %110, <256 x i1> %10)
  %118 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %97, <128 x i16> %111, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %112, ptr addrspace(6) %5, i32 256, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %113, ptr addrspace(6) %5, i32 512, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %114, ptr addrspace(6) %5, i32 768, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %115, ptr addrspace(6) %5, i32 1024, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %116, ptr addrspace(6) %5, i32 1280, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %117, ptr addrspace(6) %5, i32 1536, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %118, ptr addrspace(6) %5, i32 1792, i32 1, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %86
  %119 = add i64 %7, 1
  br label %6, !llvm.loop !1

120:                                              ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
