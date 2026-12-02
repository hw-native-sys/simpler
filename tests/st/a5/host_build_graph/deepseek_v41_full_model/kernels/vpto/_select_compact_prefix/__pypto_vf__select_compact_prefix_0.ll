; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <256 x i1> @llvm.hivm.por.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8>, <256 x i8>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__select_compact_prefix_0(ptr addrspace(6) %0, i64 %1, i32 %2) #0 {
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 1792
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 18720
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %108, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %109

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = sdiv i64 %1, 256
  %12 = mul i64 %11, 256
  %13 = icmp ne i64 %1, %12
  %14 = icmp slt i64 %1, 0
  %15 = icmp ne i1 %14, false
  %16 = and i1 %13, %15
  %17 = add i64 %11, -1
  %18 = select i1 %16, i64 %17, i64 %11
  %19 = sext i32 %2 to i64
  %20 = call <256 x i1> @llvm.hivm.pset.b8(i32 9)
  %21 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -32768, <256 x i1> %10, i32 1)
  %22 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 127, <256 x i1> %10, i32 1)
  %23 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 16376, <256 x i1> %10, i32 1)
  %24 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 16384, <256 x i1> %10, i32 1)
  %25 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %10, i32 1)
  br label %26

26:                                               ; preds = %31, %9
  %27 = phi i64 [ %106, %31 ], [ 0, %9 ]
  %28 = phi <128 x i16> [ %104, %31 ], [ %25, %9 ]
  %29 = phi <128 x i16> [ %105, %31 ], [ %25, %9 ]
  %30 = icmp slt i64 %27, %18
  br i1 %30, label %31, label %107

31:                                               ; preds = %26
  %32 = mul i64 %27, 256
  %33 = trunc i64 %32 to i16
  %34 = mul i64 %32, 2
  %35 = getelementptr i8, ptr addrspace(6) %4, i64 %34
  %36 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %35, i32 0, i32 0, i32 0)
  %37 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %33, i32 0)
  %38 = sub i64 %19, %32
  %39 = icmp sgt i64 %38, 0
  %40 = select i1 %39, i64 %38, i64 0
  %41 = icmp slt i64 %40, 128
  %42 = select i1 %41, i64 %40, i64 128
  %43 = trunc i64 %42 to i32
  %44 = icmp sgt i32 %43, 0
  %45 = select i1 %44, i32 %43, i32 0
  %46 = icmp ult i32 %45, 128
  %47 = select i1 %46, i32 %45, i32 128
  %48 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 %47)
  %49 = extractvalue { <256 x i1>, i32 } %48, 0
  %50 = extractvalue { <256 x i1>, i32 } %48, 1
  %51 = add i64 %32, 128
  %52 = trunc i64 %51 to i16
  %53 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %52, i32 0)
  %54 = sub i64 %19, %51
  %55 = icmp sgt i64 %54, 0
  %56 = select i1 %55, i64 %54, i64 0
  %57 = icmp slt i64 %56, 128
  %58 = select i1 %57, i64 %56, i64 128
  %59 = trunc i64 %58 to i32
  %60 = icmp sgt i32 %59, 0
  %61 = select i1 %60, i32 %59, i32 0
  %62 = icmp ult i32 %61, 128
  %63 = select i1 %62, i32 %61, i32 128
  %64 = call { <256 x i1>, i32 } @llvm.hivm.plt.b16.v300(i32 %63)
  %65 = extractvalue { <256 x i1>, i32 } %64, 0
  %66 = extractvalue { <256 x i1>, i32 } %64, 1
  %67 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16> %37, <128 x i16> %23, <256 x i1> %10)
  %68 = bitcast <128 x bfloat> %36 to <128 x i16>
  %69 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %68, i16 15, <256 x i1> %10)
  %70 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16> %37, <128 x i16> %24, <256 x i1> %10)
  %71 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %67, <256 x i1> %49, <256 x i1> %10)
  %72 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %70, <256 x i1> %49, <256 x i1> %10)
  %73 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %21, <128 x i16> %69, <256 x i1> %10)
  %74 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %71, <256 x i1> %72, <256 x i1> %10)
  %75 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %68, <128 x i16> %73, <256 x i1> %10)
  %76 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %75, <128 x i16> %22, <256 x i1> %74)
  %77 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16> %53, <128 x i16> %23, <256 x i1> %10)
  %78 = mul i64 %32, 2
  %79 = getelementptr i8, ptr addrspace(6) %5, i64 %78
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %76, ptr addrspace(6) %79, i32 0, i32 1, i32 0, <256 x i1> %10)
  %80 = mul i64 %51, 2
  %81 = getelementptr i8, ptr addrspace(6) %4, i64 %80
  %82 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %81, i32 0, i32 0, i32 0)
  %83 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %77, <256 x i1> %65, <256 x i1> %10)
  %84 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16> %53, <128 x i16> %24, <256 x i1> %10)
  %85 = bitcast <128 x i16> %76 to <256 x i8>
  %86 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %85, <256 x i8> %85)
  %87 = extractvalue { <256 x i8>, <256 x i8> } %86, 0
  %88 = extractvalue { <256 x i8>, <256 x i8> } %86, 1
  %89 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %84, <256 x i1> %65, <256 x i1> %10)
  %90 = bitcast <128 x bfloat> %82 to <128 x i16>
  %91 = call <128 x i16> @llvm.hivm.vshrs.s.x.v128i16(<128 x i16> %90, i16 15, <256 x i1> %10)
  %92 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %28, <256 x i8> %88, <256 x i1> %20, i32 0)
  %93 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %29, <256 x i8> %88, <256 x i1> %20, i32 1)
  %94 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %83, <256 x i1> %89, <256 x i1> %10)
  %95 = call <128 x i16> @llvm.hivm.vor.x.v128i16(<128 x i16> %21, <128 x i16> %91, <256 x i1> %10)
  %96 = call <128 x i16> @llvm.hivm.vxor.x.v128i16(<128 x i16> %90, <128 x i16> %95, <256 x i1> %10)
  %97 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %96, <128 x i16> %22, <256 x i1> %94)
  %98 = bitcast <128 x i16> %97 to <256 x i8>
  %99 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %98, <256 x i8> %98)
  %100 = extractvalue { <256 x i8>, <256 x i8> } %99, 0
  %101 = extractvalue { <256 x i8>, <256 x i8> } %99, 1
  %102 = mul i64 %51, 2
  %103 = getelementptr i8, ptr addrspace(6) %5, i64 %102
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %97, ptr addrspace(6) %103, i32 0, i32 1, i32 0, <256 x i1> %10)
  %104 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %92, <256 x i8> %101, <256 x i1> %20, i32 0)
  %105 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %93, <256 x i8> %101, <256 x i1> %20, i32 1)
  call void @llvm.hivm.mem.bar.vv.all()
  %106 = add i64 %27, 1
  br label %26

107:                                              ; preds = %26
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %28, ptr addrspace(6) %0, i32 0, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %29, ptr addrspace(6) %0, i32 256, i32 1, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %107
  %108 = add i64 %7, 1
  br label %6, !llvm.loop !1

109:                                              ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
